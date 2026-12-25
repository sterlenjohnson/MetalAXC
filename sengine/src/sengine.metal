// sengine Metal kernels, M4 bring-up: dequant + Wave32 matvec for all 11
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
    for (uint j = 0; j < 8; j++) {
        out[j] = db * float((grid >> (8 * j)) & 0xFF) * ((signs & kmask_iq2xs[j]) ? -1.0f : 1.0f);
    }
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
    for (uint j = 0; j < 8; j++) {
        out[j] = db * float((grid >> (8 * j)) & 0xFF) * ((sgn & kmask_iq2xs[j]) ? -1.0f : 1.0f);
    }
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
    if (n % 4 == 0) {
        device const float4 *x4 = (device const float4 *)xr;
        device const float4 *w4 = (device const float4 *)w;
        device float4 *y4 = (device float4 *)yr;
        for (uint i = lane; i < n / 4; i += 32) { const float4 v = x4[i]; sum += dot(v, v); }
        sum = simd_sum(sum);
        const float scale = 1.0f / sqrt(sum / float(n) + eps);
        for (uint i = lane; i < n / 4; i += 32) y4[i] = x4[i] * scale * w4[i];
        return;
    }
    for (uint i = lane; i < n; i += 32) sum += xr[i] * xr[i];
    sum = simd_sum(sum);
    const float scale = 1.0f / sqrt(sum / float(n) + eps);
    for (uint i = lane; i < n; i += 32) yr[i] = xr[i] * scale * w[i];
}

// Fused per-head rmsnorm + output sigmoid gate (replaces rmsnorm_w + mul_sigmoid in SSM).
kernel void rmsnorm_mul_sigmoid(device const float *x [[buffer(0)]],
                                device const float *w [[buffer(1)]],
                                device const float *z [[buffer(2)]],
                                device float       *y [[buffer(3)]],
                                constant uint      &n [[buffer(4)]],
                                constant float     &eps [[buffer(5)]],
                                uint row  [[threadgroup_position_in_grid]],
                                uint lane [[thread_position_in_threadgroup]]) {
    device const float *xr = x + (ulong)row * n;
    device const float *zr = z + (ulong)row * n;
    device float *yr = y + (ulong)row * n;
    float sum = 0.0f;
    if (n % 4 == 0) {
        device const float4 *x4 = (device const float4 *)xr;
        device const float4 *w4 = (device const float4 *)w;
        device const float4 *z4 = (device const float4 *)zr;
        device float4 *y4 = (device float4 *)yr;
        for (uint i = lane; i < n / 4; i += 32) { const float4 v = x4[i]; sum += dot(v, v); }
        sum = simd_sum(sum);
        const float scale = 1.0f / sqrt(sum / float(n) + eps);
        for (uint i = lane; i < n / 4; i += 32) {
            y4[i] = (x4[i] * scale * w4[i]) / (1.0f + exp(-z4[i]));
        }
        return;
    }
    for (uint i = lane; i < n; i += 32) sum += xr[i] * xr[i];
    sum = simd_sum(sum);
    const float scale = 1.0f / sqrt(sum / float(n) + eps);
    for (uint i = lane; i < n; i += 32) {
        yr[i] = (xr[i] * scale * w[i]) / (1.0f + exp(-zr[i]));
    }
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

// Fused conv1d_step + SiLU (serves both GDN and PLE without a second pass).
kernel void conv1d_step_silu(device const float *x    [[buffer(0)]],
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
    y[c] = acc / (1.0f + exp(-acc));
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

// 4-TG-per-head vectorized float4 GDN recurrence for head == 128.
// Grid: n_v * 4 TGs of 128 threads (4 simdgroups/TG, 8 state rows/simdgroup).
kernel void gdn_delta_step_sg_f4(device float       *S     [[buffer(0)]],
                                 device const float *k     [[buffer(1)]],
                                 device const float *q     [[buffer(2)]],
                                 device const float *v     [[buffer(3)]],
                                 device const float *decay [[buffer(4)]],
                                 device const float *beta  [[buffer(5)]],
                                 device float       *out   [[buffer(6)]],
                                 constant uint      &head  [[buffer(7)]],
                                 constant uint      &n_k   [[buffer(8)]],
                                 constant float     &scale [[buffer(9)]],
                                 uint tg   [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint sg   [[simdgroup_index_in_threadgroup]],
                                 uint n_sg [[simdgroups_per_threadgroup]]) {
    (void)head;
    const uint hh   = tg >> 2;
    const uint tile = tg & 3u;
    const uint j0   = tile * 32u;
    const uint j1   = j0 + 32u;
    device const float4 *kd4 = (device const float4 *)(k + (ulong)(hh % n_k) * 128ul);
    device const float4 *qd4 = (device const float4 *)(q + (ulong)(hh % n_k) * 128ul);
    const float dcy = decay[hh];
    const float bt  = beta[hh];
    const float4 kr = kd4[lane];
    const float4 qr = qd4[lane];
    for (uint j = j0 + sg; j < j1; j += n_sg) {
        device float4 *Mr4 = (device float4 *)(S + ((ulong)hh * 128ul + (ulong)j) * 128ul);
        float4 m = Mr4[lane] * dcy;
        const float s = simd_sum(dot(m, kr));
        const float dj = (v[(ulong)hh * 128ul + j] - s) * bt;
        m = fma(dj, kr, m);
        Mr4[lane] = m;
        const float o = simd_sum(dot(m, qr));
        if (lane == 0u) out[(ulong)hh * 128ul + j] = o * scale;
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
kernel void hc_mix_combine(device const float *xn    [[buffer(0)]],
                          device const float *gate  [[buffer(1)]],
                          device float       *mixed [[buffer(2)]],
                          constant uint      &n     [[buffer(3)]],
                          constant uint      &hc    [[buffer(4)]],
                          uint j [[thread_position_in_grid]]) {
    if (j >= n) return;
    float acc = 0.0f;
    for (uint s = 0; s < hc; s++) {
        const uint i = j + s * n;
        acc += xn[i] / (1.0f + exp(-gate[i]));
    }
    mixed[j] = acc / float(hc);
}

// hc_combine: res[j + s*n] += block_out[j] * 2*sigmoid(inject[s]/hc).
kernel void hc_combine(device float       *res       [[buffer(0)]],
                      device const float *block_out [[buffer(1)]],
                      device const float *inject    [[buffer(2)]],
                      constant uint      &n         [[buffer(3)]],
                      constant uint      &hc        [[buffer(4)]],
                      uint gid [[thread_position_in_grid]]) {
    const uint s = gid / n, j = gid % n;
    if (s >= hc) return;
    const float w = 2.0f / (1.0f + exp(-inject[s] / float(hc)));
    res[gid] += block_out[j] * w;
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

// l2norm per row: 1/max(sqrt(sum), eps), matching ggml's L2_NORM.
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
        const float s = 1.0f / max(sqrt(sum), eps);
        for (uint i = lane; i < n / 4; i += 32) y4[i] = x4[i] * s;
        return;
    }
    for (uint i = lane; i < n; i += 32) sum += xr[i] * xr[i];
    sum = simd_sum(sum);
    const float s = 1.0f / max(sqrt(sum), eps);
    for (uint i = lane; i < n; i += 32) yr[i] = xr[i] * s;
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

// Fused ssm_gates + gdn_params: directly produces decay and beta.
kernel void ssm_gates_decay(device const float *ba    [[buffer(0)]],
                            device const float *dt    [[buffer(1)]],
                            device const float *a     [[buffer(2)]],
                            device float       *decay [[buffer(3)]],
                            device float       *beta  [[buffer(4)]],
                            constant uint      &n_v   [[buffer(5)]],
                            uint hh [[thread_position_in_grid]]) {
    if (hh >= n_v) return;
    beta[hh] = 1.0f / (1.0f + exp(-ba[hh]));
    const float x = ba[n_v + hh] + dt[hh];
    const float sp = x > 20.0f ? x : log(1.0f + exp(x));
    decay[hh] = exp(a[hh] * sp);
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
    if (hd % 4 == 0) {
        device const float4 *x4 = (device const float4 *)xh;
        device const float4 *g4_in = (device const float4 *)(xh + hd);
        device const float4 *w4 = (device const float4 *)w;
        device float4 *q4 = (device float4 *)qh;
        device float4 *g4 = (device float4 *)gh;
        for (uint i = lane; i < hd / 4; i += 32) { const float4 v = x4[i]; sum += dot(v, v); }
        sum = simd_sum(sum);
        const float scale = 1.0f / sqrt(sum / float(hd) + eps);
        for (uint i = lane; i < hd / 4; i += 32) {
            q4[i] = x4[i] * scale * w4[i];
            g4[i] = g4_in[i];
        }
        return;
    }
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
        device const float *ki = k + (ulong)sel[i] * kv_dim + (ulong)kvh * hd;
        float acc = 0.0f;
        for (uint d = lane; d < hd; d += 32) acc += qh[d] * ki[d];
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
                acc += scores[i] * v[(ulong)sel[i] * kv_dim + (ulong)kvh * hd + d];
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

// Quantize one f32 K or V vector (kv_dim elements, multiple of 32) into
// Q8_0 blocks (34 bytes per 32 floats) at row `pos` of dst.
// Grid: kv_blocks (= kv_dim / 32) threadgroups of 32 threads.
kernel void kv_write_q8_0(device const float *src       [[buffer(0)]],
                          device uchar       *dst       [[buffer(1)]],
                          constant uint      &pos       [[buffer(2)]],
                          constant uint      &kv_blocks [[buffer(3)]],
                          uint tg   [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
    if (tg >= kv_blocks) return;
    const float x = src[tg * 32u + lane];
    const float amax = simd_max(fabs(x));
    const float d = amax / 127.0f;
    const float id = amax > 0.0f ? (127.0f / amax) : 0.0f;
    device uchar *blk = dst + ((ulong)pos * (ulong)kv_blocks + (ulong)tg) * 34ul;
    if (lane == 0) {
        const ushort dh = as_type<ushort>(half(d));
        blk[0] = uchar(dh & 0xFFu);
        blk[1] = uchar(dh >> 8);
    }
    const int q = clamp(int(rint(x * id)), -127, 127);
    blk[2u + lane] = uchar(char(q));
}

// Selected-key attention reading Q8_0 K and V caches (34 bytes per 32 floats).
// Same grid/threadgroup shape as attn_sel: nh threadgroups of 256 threads (8 warps).
kernel void attn_sel_q8_0(device const float *q      [[buffer(0)]],
                          device const uchar *k      [[buffer(1)]],
                          device const uchar *v      [[buffer(2)]],
                          device const uint  *sel    [[buffer(3)]],
                          constant uint      &n_sel  [[buffer(4)]],
                          device float       *out    [[buffer(5)]],
                          constant uint      &hd     [[buffer(6)]],
                          constant uint      &kv_dim [[buffer(7)]],
                          constant uint      &nkv    [[buffer(8)]],
                          constant uint      &nh     [[buffer(9)]],
                          constant float     &scale  [[buffer(10)]],
                          uint hh   [[threadgroup_position_in_grid]],
                          uint tid  [[thread_position_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint warp [[simdgroup_index_in_threadgroup]],
                          uint nw   [[simdgroups_per_threadgroup]]) {
    threadgroup float scores[ATTN_MAX_SEL];
    threadgroup float red[32 * ATTN_MAX_WARPS];
    threadgroup float total;
    if (n_sel > ATTN_MAX_SEL || nw > ATTN_MAX_WARPS) return;
    const uint stride = nw * 32;
    const uint kvh = hh * nkv / nh;
    const uint n_blk = hd / 32;
    const ulong row_bytes = (ulong)(kv_dim / 32) * 34ul;
    const ulong head_off  = (ulong)(kvh * n_blk) * 34ul;
    device const float *qh = q + (ulong)hh * hd;

    for (uint i = warp; i < n_sel; i += nw) {
        device const uchar *ki = k + (ulong)sel[i] * row_bytes + head_off;
        float acc = 0.0f;
        for (uint b = 0; b < n_blk; b++) {
            device const uchar *blk = ki + (ulong)b * 34ul;
            const float d = float(as_type<half>(ushort(ushort(blk[0]) | ushort(ushort(blk[1]) << 8))));
            acc += qh[b * 32 + lane] * (d * float(char(blk[2 + lane])));
        }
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
        float t = 0.0f;
        for (uint w = 0; w < nw; w++) t += red[w];
        total = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < n_sel; i += stride) scores[i] /= total;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float *oh = out + (ulong)hh * hd;
    for (uint b = 0; b < n_blk; b++) {
        const uint d = b * 32 + lane;
        float acc = 0.0f;
        for (uint i = warp; i < n_sel; i += nw) {
            device const uchar *blk = v + (ulong)sel[i] * row_bytes + head_off + (ulong)b * 34ul;
            const float sc = float(as_type<half>(ushort(ushort(blk[0]) | ushort(ushort(blk[1]) << 8))));
            acc += scores[i] * (sc * float(char(blk[2 + lane])));
        }
        red[warp * 32 + lane] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp == 0) {
            float t = 0.0f;
            for (uint w = 0; w < nw; w++) t += red[w * 32 + lane];
            oh[d] = t;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Write one completed pooled QSA indexer key (idx_dim floats) as FP16 into
// Private VRAM pool row `block_idx`. Grid: 1 threadgroup of <= 256 threads.
kernel void qsa_pool_write_f16(device const float *src       [[buffer(0)]],
                               device half        *pool      [[buffer(1)]],
                               constant uint      &block_idx [[buffer(2)]],
                               constant uint      &idx_dim   [[buffer(3)]],
                               uint tid [[thread_position_in_threadgroup]],
                               uint nt  [[threads_per_threadgroup]]) {
    device half *dst = pool + (ulong)block_idx * (ulong)idx_dim;
    for (uint i = tid; i < idx_dim; i += nt) {
        dst[i] = half(src[i]);
    }
}

// Score every pooled QSA indexer key (FP16 in Private VRAM) against the
// current query heads `iq` ([n_ih, idx_dim] FP32):
//   scores[p] = inv_sq * sum_{hh=0..n_ih-1} max(dot(iq[hh], pool[p]), 0)
// One simdgroup (32 lanes) per pooled block p; 8 simdgroups per threadgroup.
kernel void qsa_pool_score(device const float *iq      [[buffer(0)]],
                           device const half  *pool    [[buffer(1)]],
                           device float       *scores  [[buffer(2)]],
                           constant uint      &idx_dim [[buffer(3)]],
                           constant uint      &n_ih    [[buffer(4)]],
                           constant uint      &n_pool  [[buffer(5)]],
                           constant float     &inv_sq  [[buffer(6)]],
                           uint tg   [[threadgroup_position_in_grid]],
                           uint warp [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint nw   [[simdgroups_per_threadgroup]]) {
    const uint p = tg * nw + warp;
    if (p >= n_pool) return;
    device const half *pk = pool + (ulong)p * (ulong)idx_dim;
    float s = 0.0f;
    if ((idx_dim & 3u) == 0u) {
        const uint n4 = idx_dim >> 2;
        device const half4 *pk4 = (device const half4 *)pk;
        for (uint hh = 0; hh < n_ih; hh++) {
            device const float4 *qh4 = (device const float4 *)(iq + (ulong)hh * (ulong)idx_dim);
            float acc = 0.0f;
            for (uint i = lane; i < n4; i += 32) {
                acc += dot(qh4[i], float4(pk4[i]));
            }
            const float d = simd_sum(acc);
            if (d > 0.0f) s += d;
        }
    } else {
        for (uint hh = 0; hh < n_ih; hh++) {
            device const float *qh = iq + (ulong)hh * (ulong)idx_dim;
            float acc = 0.0f;
            for (uint i = lane; i < idx_dim; i += 32) {
                acc += qh[i] * float(pk[i]);
            }
            const float d = simd_sum(acc);
            if (d > 0.0f) s += d;
        }
    }
    if (lane == 0) scores[p] = s * inv_sq;
}

// GQA Split-K FlashDecoding for Q8_0 KV (hd == 256, gqa = nh / nkv <= 8).
// Each threadgroup (256 threads = 8 warps) processes one KV head over one
// split of sel[0..n_sel): all 8 warps cooperatively dequantize one K and one V
// row (1 Q8_0 block per warp) into 2 KiB of LDS, then each warp updates its
// own Q head's online softmax state in registers.
// Grid: nkv * n_splits threadgroups of 256 threads.
#define ATTN_MAX_SPLITS 32

kernel void attn_gqa_q8_split(device const float *q         [[buffer(0)]],
                              device const uchar *k         [[buffer(1)]],
                              device const uchar *v         [[buffer(2)]],
                              device const uint  *sel       [[buffer(3)]],
                              device const uint  *n_sel_buf [[buffer(4)]],
                              device float       *part_ml   [[buffer(5)]],
                              device float       *part_o    [[buffer(6)]],
                              constant uint      &kv_dim    [[buffer(7)]],
                              constant uint      &nkv       [[buffer(8)]],
                              constant uint      &nh        [[buffer(9)]],
                              constant float     &scale     [[buffer(10)]],
                              constant uint      &n_splits  [[buffer(11)]],
                              uint tg   [[threadgroup_position_in_grid]],
                              uint warp [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float k_sh[256];
    threadgroup float v_sh[256];
    const uint kvh = tg / n_splits;
    const uint sp  = tg % n_splits;
    if (kvh >= nkv || sp >= n_splits) return;
    const uint gqa = nh / nkv;
    const uint n_sel = min(n_sel_buf[0], (uint)ATTN_MAX_SEL);
    const uint chunk = (n_sel + n_splits - 1u) / n_splits;
    const uint i0 = sp * chunk;
    const uint i1 = min(i0 + chunk, n_sel);

    const uint hh = kvh * gqa + warp;
    const bool active_q = warp < gqa;

    if (i0 >= i1) {
        if (active_q) {
            const ulong slot = (ulong)hh * (ulong)n_splits + (ulong)sp;
            if (lane == 0) {
                part_ml[slot * 2ul + 0ul] = -INFINITY;
                part_ml[slot * 2ul + 1ul] = 0.0f;
            }
            device float *po = part_o + slot * 256ul;
            for (uint b = 0; b < 8; b++) po[b * 32u + lane] = 0.0f;
        }
        return;
    }

    float qreg[8];
    if (active_q) {
        device const float *qh = q + (ulong)hh * 256ul;
        for (uint b = 0; b < 8; b++) qreg[b] = qh[b * 32u + lane];
    }

    float m = -INFINITY;
    float l = 0.0f;
    float oreg[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

    const ulong row_bytes = (ulong)(kv_dim / 32u) * 34ul;
    const ulong head_off  = (ulong)(kvh * 8u) * 34ul;

    for (uint i = i0; i < i1; i++) {
        const ulong pos_i = (ulong)sel[i];
        device const uchar *kblk = k + pos_i * row_bytes + head_off + (ulong)warp * 34ul;
        device const uchar *vblk = v + pos_i * row_bytes + head_off + (ulong)warp * 34ul;
        const float dk = float(as_type<half>(ushort(ushort(kblk[0]) | ushort(ushort(kblk[1]) << 8))));
        const float dv = float(as_type<half>(ushort(ushort(vblk[0]) | ushort(ushort(vblk[1]) << 8))));
        k_sh[warp * 32u + lane] = dk * float(char(kblk[2u + lane]));
        v_sh[warp * 32u + lane] = dv * float(char(vblk[2u + lane]));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active_q) {
            float acc = 0.0f;
            for (uint b = 0; b < 8; b++) acc = fma(qreg[b], k_sh[b * 32u + lane], acc);
            const float s = simd_sum(acc) * scale;
            if (i == i0) {
                m = s;
                l = 1.0f;
                for (uint b = 0; b < 8; b++) oreg[b] = v_sh[b * 32u + lane];
            } else {
                const float m_new = max(m, s);
                const float alpha = exp(m - m_new);
                const float p     = exp(s - m_new);
                l = fma(l, alpha, p);
                m = m_new;
                for (uint b = 0; b < 8; b++) {
                    oreg[b] = fma(p, v_sh[b * 32u + lane], oreg[b] * alpha);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active_q) {
        const ulong slot = (ulong)hh * (ulong)n_splits + (ulong)sp;
        if (lane == 0) {
            part_ml[slot * 2ul + 0ul] = m;
            part_ml[slot * 2ul + 1ul] = l;
        }
        device float *po = part_o + slot * 256ul;
        for (uint b = 0; b < 8; b++) po[b * 32u + lane] = oreg[b];
    }
}

// Same GQA Split-K FlashDecoding for FP32 KV caches (short context).
kernel void attn_gqa_f32_split(device const float *q         [[buffer(0)]],
                               device const float *k         [[buffer(1)]],
                               device const float *v         [[buffer(2)]],
                               device const uint  *sel       [[buffer(3)]],
                               device const uint  *n_sel_buf [[buffer(4)]],
                               device float       *part_ml   [[buffer(5)]],
                               device float       *part_o    [[buffer(6)]],
                               constant uint      &kv_dim    [[buffer(7)]],
                               constant uint      &nkv       [[buffer(8)]],
                               constant uint      &nh        [[buffer(9)]],
                               constant float     &scale     [[buffer(10)]],
                               constant uint      &n_splits  [[buffer(11)]],
                               uint tg   [[threadgroup_position_in_grid]],
                               uint warp [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float k_sh[256];
    threadgroup float v_sh[256];
    const uint kvh = tg / n_splits;
    const uint sp  = tg % n_splits;
    if (kvh >= nkv || sp >= n_splits) return;
    const uint gqa = nh / nkv;
    const uint n_sel = min(n_sel_buf[0], (uint)ATTN_MAX_SEL);
    const uint chunk = (n_sel + n_splits - 1u) / n_splits;
    const uint i0 = sp * chunk;
    const uint i1 = min(i0 + chunk, n_sel);

    const uint hh = kvh * gqa + warp;
    const bool active_q = warp < gqa;

    if (i0 >= i1) {
        if (active_q) {
            const ulong slot = (ulong)hh * (ulong)n_splits + (ulong)sp;
            if (lane == 0) {
                part_ml[slot * 2ul + 0ul] = -INFINITY;
                part_ml[slot * 2ul + 1ul] = 0.0f;
            }
            device float *po = part_o + slot * 256ul;
            for (uint b = 0; b < 8; b++) po[b * 32u + lane] = 0.0f;
        }
        return;
    }

    float qreg[8];
    if (active_q) {
        device const float *qh = q + (ulong)hh * 256ul;
        for (uint b = 0; b < 8; b++) qreg[b] = qh[b * 32u + lane];
    }

    float m = -INFINITY;
    float l = 0.0f;
    float oreg[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    const ulong head_off = (ulong)kvh * 256ul;

    for (uint i = i0; i < i1; i++) {
        const ulong base = (ulong)sel[i] * (ulong)kv_dim + head_off + (ulong)(warp * 32u + lane);
        k_sh[warp * 32u + lane] = k[base];
        v_sh[warp * 32u + lane] = v[base];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active_q) {
            float acc = 0.0f;
            for (uint b = 0; b < 8; b++) acc = fma(qreg[b], k_sh[b * 32u + lane], acc);
            const float s = simd_sum(acc) * scale;
            if (i == i0) {
                m = s;
                l = 1.0f;
                for (uint b = 0; b < 8; b++) oreg[b] = v_sh[b * 32u + lane];
            } else {
                const float m_new = max(m, s);
                const float alpha = exp(m - m_new);
                const float p     = exp(s - m_new);
                l = fma(l, alpha, p);
                m = m_new;
                for (uint b = 0; b < 8; b++) {
                    oreg[b] = fma(p, v_sh[b * 32u + lane], oreg[b] * alpha);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active_q) {
        const ulong slot = (ulong)hh * (ulong)n_splits + (ulong)sp;
        if (lane == 0) {
            part_ml[slot * 2ul + 0ul] = m;
            part_ml[slot * 2ul + 1ul] = l;
        }
        device float *po = part_o + slot * 256ul;
        for (uint b = 0; b < 8; b++) po[b * 32u + lane] = oreg[b];
    }
}

// Merge split-K online-softmax partials across n_splits -> out[nh, 256].
// Grid: nh threadgroups of 256 threads (zero barriers needed).
kernel void attn_split_reduce(device const float *part_ml  [[buffer(0)]],
                              device const float *part_o   [[buffer(1)]],
                              device float       *out      [[buffer(2)]],
                              constant uint      &n_splits [[buffer(3)]],
                              uint hh  [[threadgroup_position_in_grid]],
                              uint tid [[thread_position_in_threadgroup]]) {
    float m_all = -INFINITY;
    const ulong base_slot = (ulong)hh * (ulong)n_splits;
    for (uint sp = 0; sp < n_splits; sp++) {
        const float lp = part_ml[(base_slot + sp) * 2ul + 1ul];
        if (lp > 0.0f) {
            m_all = max(m_all, part_ml[(base_slot + sp) * 2ul + 0ul]);
        }
    }
    float l_all = 0.0f;
    float o_all = 0.0f;
    for (uint sp = 0; sp < n_splits; sp++) {
        const float lp = part_ml[(base_slot + sp) * 2ul + 1ul];
        if (lp > 0.0f) {
            const float mp = part_ml[(base_slot + sp) * 2ul + 0ul];
            const float w = exp(mp - m_all);
            l_all = fma(lp, w, l_all);
            o_all = fma(part_o[(base_slot + sp) * 256ul + tid], w, o_all);
        }
    }
    out[(ulong)hh * 256ul + tid] = l_all > 0.0f ? (o_all / l_all) : 0.0f;
}

// GPU-side QSA raw-key ring update + pooled-block commit (mean -> RMSNorm ->
// NeoX RoPE -> FP16 store). Eliminates host readback of idx_raw and ik_norm.
// Grid: 1 threadgroup of 32 threads (1 simdgroup).
kernel void qsa_pool_push_f16(device const float *idx_raw      [[buffer(0)]],
                              device const float *ik_norm      [[buffer(1)]],
                              device float       *idx_raw_ring [[buffer(2)]],
                              device half        *idx_pool     [[buffer(3)]],
                              constant uint      &pos          [[buffer(4)]],
                              constant uint      &ratio        [[buffer(5)]],
                              constant uint      &idx_dim      [[buffer(6)]],
                              constant uint      &n_rot        [[buffer(7)]],
                              constant float     &freq_base    [[buffer(8)]],
                              constant float     &eps          [[buffer(9)]],
                              constant uint      &commit_new   [[buffer(10)]],
                              uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float acc[512];
    if (commit_new != 0u && pos >= ratio && ratio > 0u) {
        const float inv_r = 1.0f / float(ratio);
        float ss = 0.0f;
        for (uint j = lane; j < idx_dim; j += 32u) {
            float sum = 0.0f;
            for (uint i = 0; i < ratio; i++) sum += idx_raw_ring[i * idx_dim + j];
            const float v = sum * inv_r;
            acc[j] = v;
            ss = fma(v, v, ss);
        }
        const float sc = rsqrt(simd_sum(ss) / float(idx_dim) + eps);
        for (uint j = lane; j < idx_dim; j += 32u) {
            acc[j] = acc[j] * sc * ik_norm[j];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint half_r = n_rot >> 1;
        const float rpos = float(pos - ratio);
        for (uint p = lane; p < half_r; p += 32u) {
            const float theta = rpos * pow(freq_base, -2.0f * float(p) / float(n_rot));
            const float c = cos(theta), s = sin(theta);
            const float x0 = acc[p], x1 = acc[p + half_r];
            acc[p]          = x0 * c - x1 * s;
            acc[p + half_r] = x0 * s + x1 * c;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        device half *dst = idx_pool + (ulong)(pos / ratio - 1u) * (ulong)idx_dim;
        for (uint j = lane; j < idx_dim; j += 32u) dst[j] = half(acc[j]);
    }
    if (ratio > 0u) {
        device float *slot = idx_raw_ring + (ulong)(pos % ratio) * (ulong)idx_dim;
        for (uint j = lane; j < idx_dim; j += 32u) slot[j] = idx_raw[j];
    }
}

// Exact GPU QSA top-K selection using 3-pass (11/11/10-bit) radix selection on
// non-negative float scores. Breaks ties in favor of lower block index and
// emits strictly ascending token indices into sel_idx[0..n_sel), matching the
// CPU reference bit-for-bit without any host synchronization.
// Grid: 1 threadgroup of 256 threads.
kernel void qsa_topk_sel(device const float *scores    [[buffer(0)]],
                         device uint        *sel_idx   [[buffer(1)]],
                         device uint        *n_sel_out [[buffer(2)]],
                         constant uint      &pos       [[buffer(3)]],
                         constant uint      &ratio     [[buffer(4)]],
                         constant uint      &top_k     [[buffer(5)]],
                         constant uint      &max_sel   [[buffer(6)]],
                         uint tid [[thread_position_in_threadgroup]]) {
    threadgroup atomic_uint hist[2048];
    threadgroup uint tg_gt[256];
    threadgroup uint tg_eq[256];
    threadgroup uint tg_off[256];
    threadgroup uint meta[8]; // 0=b1, 1=prefix, 2=k_rem, 3=thresh, 4=ties_allowed

    if (ratio == 0u) {
        const uint start = (pos + 1u > max_sel) ? (pos + 1u - max_sel) : 0u;
        const uint cnt = pos + 1u - start;
        for (uint j = tid; j < cnt; j += 256u) sel_idx[j] = start + j;
        if (tid == 0u) n_sel_out[0] = cnt;
        return;
    }

    const uint block = pos / ratio;
    const uint n_pool = block;
    uint tail_start = block * ratio;
    const uint tail_min = (pos + 1u > max_sel) ? (pos + 1u - max_sel) : 0u;
    if (tail_start < tail_min) tail_start = tail_min;
    const uint recent = pos - tail_start + 1u;
    const uint old_budget = max_sel - recent;
    uint n_top = top_k / ratio;
    if (n_top > n_pool) n_top = n_pool;
    if (n_top > old_budget / ratio) n_top = old_budget / ratio;

    // Fast path: all pooled blocks fit (covers all positions <= top_k).
    if (n_top == n_pool) {
        const uint total = n_pool * ratio + recent;
        for (uint j = tid; j < n_pool * ratio; j += 256u) sel_idx[j] = j;
        for (uint j = tid; j < recent; j += 256u) sel_idx[n_pool * ratio + j] = tail_start + j;
        if (tid == 0u) n_sel_out[0] = total;
        return;
    }
    if (n_top == 0u) {
        for (uint j = tid; j < recent; j += 256u) sel_idx[j] = tail_start + j;
        if (tid == 0u) n_sel_out[0] = recent;
        return;
    }

    // Pass 1: top 11 bits [31:21] (scores >= 0, so IEEE float bits are order-preserving).
    for (uint b = tid; b < 2048u; b += 256u) atomic_store_explicit(&hist[b], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p = tid; p < n_pool; p += 256u) {
        const uint k = as_type<uint>(max(scores[p], 0.0f));
        atomic_fetch_add_explicit(&hist[k >> 21], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint rem = n_top;
        uint b1 = 0u;
        for (int b = 2047; b >= 0; b--) {
            const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
            if (c >= rem) { b1 = (uint)b; break; }
            rem -= c;
        }
        meta[0] = b1;
        meta[1] = b1 << 21;
        meta[2] = rem;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 2: middle 11 bits [20:10].
    const uint b1 = meta[0];
    for (uint b = tid; b < 2048u; b += 256u) atomic_store_explicit(&hist[b], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p = tid; p < n_pool; p += 256u) {
        const uint k = as_type<uint>(max(scores[p], 0.0f));
        if ((k >> 21) == b1) {
            atomic_fetch_add_explicit(&hist[(k >> 10) & 0x7FFu], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint rem = meta[2];
        uint b2 = 0u;
        for (int b = 2047; b >= 0; b--) {
            const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
            if (c >= rem) { b2 = (uint)b; break; }
            rem -= c;
        }
        meta[1] |= (b2 << 10);
        meta[2] = rem;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 3: bottom 10 bits [9:0].
    const uint top22 = meta[1] >> 10;
    for (uint b = tid; b < 1024u; b += 256u) atomic_store_explicit(&hist[b], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p = tid; p < n_pool; p += 256u) {
        const uint k = as_type<uint>(max(scores[p], 0.0f));
        if ((k >> 10) == top22) {
            atomic_fetch_add_explicit(&hist[k & 0x3FFu], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint rem = meta[2];
        uint b3 = 0u;
        for (int b = 1023; b >= 0; b--) {
            const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
            if (c >= rem) { b3 = (uint)b; break; }
            rem -= c;
        }
        meta[3] = meta[1] | b3; // exact threshold
        meta[4] = rem;          // exact count of ties (key == thresh) to take
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 4: contiguous ascending slices -> exact lower-index tie-breaking
    // and strictly ascending sel_idx output.
    const uint thresh = meta[3];
    const uint ties_allowed = meta[4];
    const uint p0 = (uint)(((ulong)tid * (ulong)n_pool) / 256ul);
    const uint p1 = (uint)(((ulong)(tid + 1u) * (ulong)n_pool) / 256ul);
    uint gt_c = 0u, eq_c = 0u;
    for (uint p = p0; p < p1; p++) {
        const uint k = as_type<uint>(max(scores[p], 0.0f));
        if (k > thresh) gt_c++;
        else if (k == thresh) eq_c++;
    }
    tg_gt[tid] = gt_c;
    tg_eq[tid] = eq_c;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint eq_run = 0u;
        uint out_run = 0u;
        for (uint t = 0u; t < 256u; t++) {
            const uint my_eq_cnt = tg_eq[t];
            const uint my_take_eq = (eq_run < ties_allowed)
                ? min(my_eq_cnt, ties_allowed - eq_run) : 0u;
            tg_eq[t] = my_take_eq;
            tg_off[t] = out_run;
            out_run += tg_gt[t] + my_take_eq;
            eq_run += my_eq_cnt;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint my_take_eq = tg_eq[tid];
    uint out_blk = tg_off[tid];
    uint eq_taken = 0u;
    for (uint p = p0; p < p1; p++) {
        const uint k = as_type<uint>(max(scores[p], 0.0f));
        if (k > thresh || (k == thresh && eq_taken < my_take_eq)) {
            if (k == thresh) eq_taken++;
            const uint base = p * ratio;
            for (uint c = 0u; c < ratio; c++) sel_idx[out_blk * ratio + c] = base + c;
            out_blk++;
        }
    }
    if (tid == 0u) {
        const uint base_tail = n_top * ratio;
        for (uint j = 0u; j < recent; j++) sel_idx[base_tail + j] = tail_start + j;
        n_sel_out[0] = base_tail + recent;
    }
}

// Unified KV cache write & dequant helpers supporting:
//   1 = F32  (128 B / 32 elems)
//   2 = F16  ( 64 B / 32 elems)
//   3 = Q8_0 ( 34 B / 32 elems: half d + 32 x int8)
//   4 = Q5_0 ( 22 B / 32 elems: half d + u32 qh + 16 x u8 nibbles)
//   5 = Q4_0 ( 18 B / 32 elems: half d + 16 x u8 nibbles)
static inline float kv_load_lane(device const uchar *base, ulong pos_i,
                                 uint kv_blocks, uint blk_idx, uint lane,
                                 uint kv_type) {
    const ulong gblk = pos_i * (ulong)kv_blocks + (ulong)blk_idx;
    if (kv_type == 1u) {
        return ((device const float *)base)[gblk * 32ul + (ulong)lane];
    }
    if (kv_type == 2u) {
        return float(((device const half *)base)[gblk * 32ul + (ulong)lane]);
    }
    if (kv_type == 3u) {
        device const uchar *blk = base + gblk * 34ul;
        const float d = float(as_type<half>(ushort(ushort(blk[0]) | ushort(ushort(blk[1]) << 8))));
        return d * float(char(blk[2u + lane]));
    }
    if (kv_type == 4u) {
        device const uchar *blk = base + gblk * 22ul;
        const float d = float(as_type<half>(ushort(ushort(blk[0]) | ushort(ushort(blk[1]) << 8))));
        const uint qh = uint(blk[2]) | (uint(blk[3]) << 8) | (uint(blk[4]) << 16) | (uint(blk[5]) << 24);
        const uint lo = (lane < 16u) ? uint(blk[6u + lane] & 0x0Fu) : uint(blk[6u + lane - 16u] >> 4);
        const uint hi = ((qh >> lane) & 1u) << 4;
        return d * float(int(lo | hi) - 16);
    }
    // kv_type == 5u (Q4_0)
    device const uchar *blk = base + gblk * 18ul;
    const float d = float(as_type<half>(ushort(ushort(blk[0]) | ushort(ushort(blk[1]) << 8))));
    const uint q = (lane < 16u) ? uint(blk[2u + lane] & 0x0Fu) : uint(blk[2u + lane - 16u] >> 4);
    return d * float(int(q) - 8);
}

// Quantize/write one f32 K or V vector (kv_blocks * 32 elems) into dst at `pos`.
// Grid: kv_blocks threadgroups of 32 threads.
kernel void kv_write_quant(device const float *src       [[buffer(0)]],
                           device uchar       *dst       [[buffer(1)]],
                           constant uint      &pos       [[buffer(2)]],
                           constant uint      &kv_blocks [[buffer(3)]],
                           constant uint      &kv_type   [[buffer(4)]],
                           uint tg   [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    if (tg >= kv_blocks) return;
    const float x = src[tg * 32u + lane];
    const ulong gblk = (ulong)pos * (ulong)kv_blocks + (ulong)tg;
    if (kv_type == 1u) {
        ((device float *)dst)[gblk * 32ul + (ulong)lane] = x;
        return;
    }
    if (kv_type == 2u) {
        ((device half *)dst)[gblk * 32ul + (ulong)lane] = half(x);
        return;
    }
    const float amax = simd_max(fabs(x));
    if (kv_type == 3u) {
        const float d = amax / 127.0f;
        const float id = amax > 0.0f ? (127.0f / amax) : 0.0f;
        device uchar *blk = dst + gblk * 34ul;
        if (lane == 0u) {
            const ushort dh = as_type<ushort>(half(d));
            blk[0] = uchar(dh & 0xFFu);
            blk[1] = uchar(dh >> 8);
        }
        const int q = clamp(int(rint(x * id)), -127, 127);
        blk[2u + lane] = uchar(char(q));
        return;
    }
    if (kv_type == 4u) {
        const float d = amax / 15.0f;
        const float id = amax > 0.0f ? (15.0f / amax) : 0.0f;
        const uint q = uint(clamp(int(rint(x * id)) + 16, 0, 31));
        // Disjoint bit per lane 0..31 -> simd_sum equals bitwise OR.
        const uint qh = simd_sum(((q >> 4) & 1u) << lane);
        const uint hi_n = simd_shuffle(q, lane ^ 16u) & 0x0Fu;
        device uchar *blk = dst + gblk * 22ul;
        if (lane == 0u) {
            const ushort dh = as_type<ushort>(half(d));
            blk[0] = uchar(dh & 0xFFu);
            blk[1] = uchar(dh >> 8);
            blk[2] = uchar(qh & 0xFFu);
            blk[3] = uchar((qh >> 8) & 0xFFu);
            blk[4] = uchar((qh >> 16) & 0xFFu);
            blk[5] = uchar((qh >> 24) & 0xFFu);
        }
        if (lane < 16u) {
            blk[6u + lane] = uchar((q & 0x0Fu) | (hi_n << 4));
        }
        return;
    }
    // kv_type == 5u (Q4_0)
    const float d = amax / 7.0f;
    const float id = amax > 0.0f ? (7.0f / amax) : 0.0f;
    const uint q = uint(clamp(int(rint(x * id)) + 8, 0, 15));
    const uint hi_n = simd_shuffle(q, lane ^ 16u) & 0x0Fu;
    device uchar *blk = dst + gblk * 18ul;
    if (lane == 0u) {
        const ushort dh = as_type<ushort>(half(d));
        blk[0] = uchar(dh & 0xFFu);
        blk[1] = uchar(dh >> 8);
    }
    if (lane < 16u) {
        blk[2u + lane] = uchar((q & 0x0Fu) | (hi_n << 4));
    }
}

// Unified GQA Split-K FlashDecoding for F32/F16/Q8_0/Q5_0/Q4_0 KV caches
// (hd == 256, gqa = nh / nkv <= 8). Grid: nkv * n_splits TGs of 256 threads.
kernel void attn_gqa_kv_split(device const float *q         [[buffer(0)]],
                              device const uchar *k         [[buffer(1)]],
                              device const uchar *v         [[buffer(2)]],
                              device const uint  *sel       [[buffer(3)]],
                              device const uint  *n_sel_buf [[buffer(4)]],
                              device float       *part_ml   [[buffer(5)]],
                              device float       *part_o    [[buffer(6)]],
                              constant uint      &kv_dim    [[buffer(7)]],
                              constant uint      &nkv       [[buffer(8)]],
                              constant uint      &nh        [[buffer(9)]],
                              constant float     &scale     [[buffer(10)]],
                              constant uint      &n_splits  [[buffer(11)]],
                              constant uint      &kv_type   [[buffer(12)]],
                              uint tg   [[threadgroup_position_in_grid]],
                              uint warp [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float k_sh[256];
    threadgroup float v_sh[256];
    const uint kvh = tg / n_splits;
    const uint sp  = tg % n_splits;
    if (kvh >= nkv || sp >= n_splits) return;
    const uint gqa = nh / nkv;
    const uint n_sel = min(n_sel_buf[0], (uint)ATTN_MAX_SEL);
    const uint chunk = (n_sel + n_splits - 1u) / n_splits;
    const uint i0 = sp * chunk;
    const uint i1 = min(i0 + chunk, n_sel);

    const uint hh = kvh * gqa + warp;
    const bool active_q = warp < gqa;

    if (i0 >= i1) {
        if (active_q) {
            const ulong slot = (ulong)hh * (ulong)n_splits + (ulong)sp;
            if (lane == 0u) {
                part_ml[slot * 2ul + 0ul] = -INFINITY;
                part_ml[slot * 2ul + 1ul] = 0.0f;
            }
            device float *po = part_o + slot * 256ul;
            for (uint b = 0; b < 8; b++) po[b * 32u + lane] = 0.0f;
        }
        return;
    }

    float qreg[8];
    if (active_q) {
        device const float *qh = q + (ulong)hh * 256ul;
        for (uint b = 0; b < 8; b++) qreg[b] = qh[b * 32u + lane];
    }

    float m = -INFINITY;
    float l = 0.0f;
    float oreg[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

    const uint kv_blocks = kv_dim / 32u;
    const uint blk_idx = kvh * 8u + warp;

    for (uint i = i0; i < i1; i++) {
        const ulong pos_i = (ulong)sel[i];
        k_sh[warp * 32u + lane] = kv_load_lane(k, pos_i, kv_blocks, blk_idx, lane, kv_type);
        v_sh[warp * 32u + lane] = kv_load_lane(v, pos_i, kv_blocks, blk_idx, lane, kv_type);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active_q) {
            float acc = 0.0f;
            for (uint b = 0; b < 8; b++) acc = fma(qreg[b], k_sh[b * 32u + lane], acc);
            const float s = simd_sum(acc) * scale;
            if (i == i0) {
                m = s;
                l = 1.0f;
                for (uint b = 0; b < 8; b++) oreg[b] = v_sh[b * 32u + lane];
            } else {
                const float m_new = max(m, s);
                const float alpha = exp(m - m_new);
                const float p     = exp(s - m_new);
                l = fma(l, alpha, p);
                m = m_new;
                for (uint b = 0; b < 8; b++) {
                    oreg[b] = fma(p, v_sh[b * 32u + lane], oreg[b] * alpha);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active_q) {
        const ulong slot = (ulong)hh * (ulong)n_splits + (ulong)sp;
        if (lane == 0u) {
            part_ml[slot * 2ul + 0ul] = m;
            part_ml[slot * 2ul + 1ul] = l;
        }
        device float *po = part_o + slot * 256ul;
        for (uint b = 0; b < 8; b++) po[b * 32u + lane] = oreg[b];
    }
}

// General selected-key attention for any KV quant type (F32/F16/Q8_0/Q5_0/Q4_0).
// Fallback when hd != 256 or host QSA path is used.
kernel void attn_sel_kv(device const float *q       [[buffer(0)]],
                        device const uchar *k       [[buffer(1)]],
                        device const uchar *v       [[buffer(2)]],
                        device const uint  *sel     [[buffer(3)]],
                        constant uint      &n_sel   [[buffer(4)]],
                        device float       *out     [[buffer(5)]],
                        constant uint      &hd      [[buffer(6)]],
                        constant uint      &kv_dim  [[buffer(7)]],
                        constant uint      &nkv     [[buffer(8)]],
                        constant uint      &nh      [[buffer(9)]],
                        constant float     &scale   [[buffer(10)]],
                        constant uint      &kv_type [[buffer(11)]],
                        uint hh   [[threadgroup_position_in_grid]],
                        uint tid  [[thread_position_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint warp [[simdgroup_index_in_threadgroup]],
                        uint nw   [[simdgroups_per_threadgroup]]) {
    threadgroup float scores[ATTN_MAX_SEL];
    threadgroup float red[32 * ATTN_MAX_WARPS];
    threadgroup float total;
    if (n_sel > ATTN_MAX_SEL || nw > ATTN_MAX_WARPS) return;
    const uint stride = nw * 32u;
    const uint kvh = hh * nkv / nh;
    const uint n_blk = hd / 32u;
    const uint kv_blocks = kv_dim / 32u;
    const uint head_blk0 = kvh * n_blk;
    device const float *qh = q + (ulong)hh * (ulong)hd;

    for (uint i = warp; i < n_sel; i += nw) {
        const ulong pos_i = (ulong)sel[i];
        float acc = 0.0f;
        for (uint b = 0; b < n_blk; b++) {
            const float kv = kv_load_lane(k, pos_i, kv_blocks, head_blk0 + b, lane, kv_type);
            acc = fma(qh[b * 32u + lane], kv, acc);
        }
        acc = simd_sum(acc) * scale;
        if (lane == 0u) scores[i] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float mx = -INFINITY;
    for (uint i = tid; i < n_sel; i += stride) mx = max(mx, scores[i]);
    mx = simd_max(mx);
    if (lane == 0u) red[warp] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float m = red[0];
        for (uint w = 1; w < nw; w++) m = max(m, red[w]);
        red[0] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mx = red[0];

    float s = 0.0f;
    for (uint i = tid; i < n_sel; i += stride) { scores[i] = exp(scores[i] - mx); s += scores[i]; }
    s = simd_sum(s);
    if (lane == 0u) red[warp] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float t = 0.0f;
        for (uint w = 0; w < nw; w++) t += red[w];
        total = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < n_sel; i += stride) scores[i] /= total;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float *oh = out + (ulong)hh * (ulong)hd;
    for (uint b = 0; b < n_blk; b++) {
        const uint d = b * 32u + lane;
        float acc = 0.0f;
        for (uint i = warp; i < n_sel; i += nw) {
            const float vv = kv_load_lane(v, (ulong)sel[i], kv_blocks, head_blk0 + b, lane, kv_type);
            acc = fma(scores[i], vv, acc);
        }
        red[warp * 32u + lane] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp == 0u) {
            float t = 0.0f;
            for (uint w = 0; w < nw; w++) t += red[w * 32u + lane];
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

// Safe 2-byte-aligned 64-bit load (two 32-bit words).
static inline uint2 u32x2_at(device const uchar *p) {
    const packed_ushort4 v = *(device const packed_ushort4 *)p;
    return uint2(uint(v.x) | (uint(v.y) << 16), uint(v.z) | (uint(v.w) << 16));
}

static inline float4 u8x4(uint w) {
    return float4(as_type<uchar4>(w));
}

// Sign masks for 8 weights from one byte: bit j set -> negative.
static inline float4 sgn4(uint s, uint4 bits) {
    return select(float4(1.0f), float4(-1.0f), (uint4(s) & bits) != 0u);
}

// Function constants shared across decode matvec kernels:
//   0: mv_scalar  - per-element fallback decoders (SG_MV_SCALAR=1)
//   1: mv_type_fc - 0xFF = runtime `type`, else compile-time specialized ggml type
//   2: mv_h16     - true = RDNA1 2x-rate half4 inner dots, FP32 outer scale/accum
constant bool mv_scalar  [[function_constant(0)]];
constant uint mv_type_fc [[function_constant(1)]];
constant bool mv_h16     [[function_constant(2)]];
constant bool mv_s32     [[function_constant(3)]]; // true = stride-32 zero-overread K-quant decoders

// Branchless IEEE-754 sign flip from packed sign bits.
static inline float4 flip_sgn4(float4 x, uint s, uint4 shifts) {
    return as_type<float4>(as_type<uint4>(x) ^ ((uint4(s) << shifts) & 0x80000000u));
}

static inline half4 flip_sgn4_h(half4 x, uint s, ushort4 shifts) {
    return as_type<half4>(as_type<ushort4>(x) ^ ((ushort4(s) << shifts) & ushort4(0x8000u)));
}

static inline float q4_K_dot8_sx(device const uchar *p, uint i, float4 x0, float4 x1,
                                 half4 hx0, half4 hx1, float sum_x) {
    const uint j = i >> 6, e = i & 63, l = e & 31, hf = e >> 5;
    uchar sc, mm;
    get_scale_min_k4(2 * j + hf, p + 4, &sc, &mm);
    const packed_half2 dm = *(device const packed_half2 *)p;
    const float d1 = float(dm.x) * float(sc);
    const float m1 = float(dm.y) * float(mm);
    const uint2 qv = u32x2_at(p + 16 + j * 32 + l);
    const uint nib = hf * 4;
    const uint va = (qv.x >> nib) & 0x0F0F0F0Fu;
    const uint vb = (qv.y >> nib) & 0x0F0F0F0Fu;
    if (mv_h16) {
        const float s = float(dot(half4(as_type<uchar4>(va)), hx0)) +
                        float(dot(half4(as_type<uchar4>(vb)), hx1));
        return d1 * s - m1 * sum_x;
    }
    return d1 * (dot(u8x4(va), x0) + dot(u8x4(vb), x1)) - m1 * sum_x;
}

static inline float q6_K_dot8_sx(device const uchar *p, uint i, float4 x0, float4 x1,
                                 half4 hx0, half4 hx1, float sum_x) {
    const uint n128 = i >> 7, e = i & 127;
    const uint grp = e >> 5, l = e & 31;
    const uint2 qlv = u32x2_at(p + n128 * 64 + l + (grp & 1) * 32);
    const uint2 qhv = u32x2_at(p + 128 + n128 * 32 + l);
    const float scale = half_at(p + 208) *
                        float(((device const char *)(p + 192))[n128 * 8 + (l >> 4) + 2 * grp]);
    const uint nib = (grp >> 1) * 4, shift = 2 * grp;
    const uint qa = ((qlv.x >> nib) & 0x0F0F0F0Fu) | (((qhv.x >> shift) & 0x03030303u) << 4);
    const uint qb = ((qlv.y >> nib) & 0x0F0F0F0Fu) | (((qhv.y >> shift) & 0x03030303u) << 4);
    if (mv_h16) {
        const float s = float(dot(half4(as_type<uchar4>(qa)), hx0)) +
                        float(dot(half4(as_type<uchar4>(qb)), hx1));
        return scale * (s - 32.0f * sum_x);
    }
    return scale * ((dot(u8x4(qa), x0) + dot(u8x4(qb), x1)) - 32.0f * sum_x);
}

// Q5_K: weight = d*sc * (nibble | high bit << 4) - dmin*m, so the 8-wide dot
// is d*sc * dot(q, x) - dmin*m * sum(x). The high bits of 8 weights sit in
// bit 2*j + hf of 8 consecutive qh bytes: one mask per 32-bit word.
static inline float q5_K_dot8_sx(device const uchar *p, uint i, float4 x0, float4 x1,
                                 half4 hx0, half4 hx1, float sum_x) {
    const uint j = i >> 6, e = i & 63, l = e & 31, hf = e >> 5;
    uchar sc, mm;
    get_scale_min_k4(2 * j + hf, p + 4, &sc, &mm);
    const packed_half2 dm = *(device const packed_half2 *)p;
    const float d1 = float(dm.x) * float(sc);
    const float m1 = float(dm.y) * float(mm);
    const uint2 qhv = u32x2_at(p + 16 + l);
    const uint2 qsv = u32x2_at(p + 48 + j * 32 + l);
    const uint nib = hf * 4, hb = 2 * j + hf;
    const uint va = ((qsv.x >> nib) & 0x0F0F0F0Fu) | (((qhv.x >> hb) & 0x01010101u) << 4);
    const uint vb = ((qsv.y >> nib) & 0x0F0F0F0Fu) | (((qhv.y >> hb) & 0x01010101u) << 4);
    if (mv_h16) {
        const float s = float(dot(half4(as_type<uchar4>(va)), hx0)) +
                        float(dot(half4(as_type<uchar4>(vb)), hx1));
        return d1 * s - m1 * sum_x;
    }
    return d1 * (dot(u8x4(va), x0) + dot(u8x4(vb), x1)) - m1 * sum_x;
}

static inline float iq2_xs_dot8(device const uchar *p, uint i, float4 x0, float4 x1,
                                half4 hx0, half4 hx1, float sum_x) {
    (void)sum_x;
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
    if (mv_h16) {
        const float d = float(dot(half4(as_type<uchar4>(uint(grid))),       flip_sgn4_h(hx0, s, ushort4(15, 14, 13, 12)))) +
                        float(dot(half4(as_type<uchar4>(uint(grid >> 32))), flip_sgn4_h(hx1, s, ushort4(11, 10, 9, 8))));
        return db * d;
    }
    return db * (dot(u8x4(uint(grid)),       flip_sgn4(x0, s, uint4(31, 30, 29, 28))) +
                 dot(u8x4(uint(grid >> 32)), flip_sgn4(x1, s, uint4(27, 26, 25, 24))));
}

static inline float iq2_s_dot8(device const uchar *p, uint i, float4 x0, float4 x1,
                               half4 hx0, half4 hx1, float sum_x) {
    (void)sum_x;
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
    if (mv_h16) {
        const float d = float(dot(half4(as_type<uchar4>(uint(grid))),       flip_sgn4_h(hx0, s, ushort4(15, 14, 13, 12)))) +
                        float(dot(half4(as_type<uchar4>(uint(grid >> 32))), flip_sgn4_h(hx1, s, ushort4(11, 10, 9, 8))));
        return db * d;
    }
    return db * (dot(u8x4(uint(grid)),       flip_sgn4(x0, s, uint4(31, 30, 29, 28))) +
                 dot(u8x4(uint(grid >> 32)), flip_sgn4(x1, s, uint4(27, 26, 25, 24))));
}

static inline float iq3_xxs_dot8(device const uchar *p, uint i, float4 x0, float4 x1,
                                 half4 hx0, half4 hx1, float sum_x) {
    (void)sum_x;
    device const uchar *qs = p + 2;
    device const uchar *ss = qs + QK_K / 4;
    const uint ib32 = i >> 5, l = (i & 31) >> 3;
    const uint aux32 = w32_at((device const ushort *)(ss + 4 * ib32));
    const float db = half_at(p) * (0.5f + float(aux32 >> 28)) * 0.5f;
    const uint s7 = (aux32 >> (7 * l)) & 127u;
    const uint s = s7 | ((popcount(s7) & 1u) << 7);
    const uint g1 = iq3xxs_grid[qs[ib32 * 8 + 2 * l + 0]];
    const uint g2 = iq3xxs_grid[qs[ib32 * 8 + 2 * l + 1]];
    if (mv_h16) {
        const float d = float(dot(half4(as_type<uchar4>(g1)), flip_sgn4_h(hx0, s, ushort4(15, 14, 13, 12)))) +
                        float(dot(half4(as_type<uchar4>(g2)), flip_sgn4_h(hx1, s, ushort4(11, 10, 9, 8))));
        return db * d;
    }
    return db * (dot(u8x4(g1), flip_sgn4(x0, s, uint4(31, 30, 29, 28))) +
                 dot(u8x4(g2), flip_sgn4(x1, s, uint4(27, 26, 25, 24))));
}

// Stride-32 zero-overread K-quant block dot helpers.
// Lanes read 32 consecutive bytes per VMEM transaction (128 B/warp for qs,
// 32 B/warp for Q5_K qh, 64 B/warp for Q6_K qh), eliminating the 2x-8x
// per-block load amplification of the 8-element-per-lane layout.
static inline float q4_K_s32_dot(device const uchar *p, uint lane, thread const float x[8]) {
    const packed_half2 dm = *(device const packed_half2 *)p;
    float d_lane = 0.0f, m_lane = 0.0f;
    if (lane < 8u) {
        uchar sc, mm;
        get_scale_min_k4(lane, p + 4, &sc, &mm);
        d_lane = float(dm.x) * float(sc);
        m_lane = float(dm.y) * float(mm);
    }
    const uchar q0 = p[16 + lane];
    const uchar q1 = p[48 + lane];
    const uchar q2 = p[80 + lane];
    const uchar q3 = p[112 + lane];
    float acc = 0.0f;
    acc = fma(fma(simd_shuffle(d_lane, 0u), float(q0 & 0xFu), -simd_shuffle(m_lane, 0u)), x[0], acc);
    acc = fma(fma(simd_shuffle(d_lane, 1u), float(q0 >> 4),    -simd_shuffle(m_lane, 1u)), x[1], acc);
    acc = fma(fma(simd_shuffle(d_lane, 2u), float(q1 & 0xFu), -simd_shuffle(m_lane, 2u)), x[2], acc);
    acc = fma(fma(simd_shuffle(d_lane, 3u), float(q1 >> 4),    -simd_shuffle(m_lane, 3u)), x[3], acc);
    acc = fma(fma(simd_shuffle(d_lane, 4u), float(q2 & 0xFu), -simd_shuffle(m_lane, 4u)), x[4], acc);
    acc = fma(fma(simd_shuffle(d_lane, 5u), float(q2 >> 4),    -simd_shuffle(m_lane, 5u)), x[5], acc);
    acc = fma(fma(simd_shuffle(d_lane, 6u), float(q3 & 0xFu), -simd_shuffle(m_lane, 6u)), x[6], acc);
    acc = fma(fma(simd_shuffle(d_lane, 7u), float(q3 >> 4),    -simd_shuffle(m_lane, 7u)), x[7], acc);
    return acc;
}

static inline float q5_K_s32_dot(device const uchar *p, uint lane, thread const float x[8]) {
    const packed_half2 dm = *(device const packed_half2 *)p;
    float d_lane = 0.0f, m_lane = 0.0f;
    if (lane < 8u) {
        uchar sc, mm;
        get_scale_min_k4(lane, p + 4, &sc, &mm);
        d_lane = float(dm.x) * float(sc);
        m_lane = float(dm.y) * float(mm);
    }
    const uint qh = uint(p[16 + lane]);
    const uchar q0 = p[48 + lane];
    const uchar q1 = p[80 + lane];
    const uchar q2 = p[112 + lane];
    const uchar q3 = p[144 + lane];
    float acc = 0.0f;
    acc = fma(fma(simd_shuffle(d_lane, 0u), float((q0 & 0xFu) | ((qh << 4) & 0x10u)), -simd_shuffle(m_lane, 0u)), x[0], acc);
    acc = fma(fma(simd_shuffle(d_lane, 1u), float((q0 >> 4)   | ((qh << 3) & 0x10u)), -simd_shuffle(m_lane, 1u)), x[1], acc);
    acc = fma(fma(simd_shuffle(d_lane, 2u), float((q1 & 0xFu) | ((qh << 2) & 0x10u)), -simd_shuffle(m_lane, 2u)), x[2], acc);
    acc = fma(fma(simd_shuffle(d_lane, 3u), float((q1 >> 4)   | ((qh << 1) & 0x10u)), -simd_shuffle(m_lane, 3u)), x[3], acc);
    acc = fma(fma(simd_shuffle(d_lane, 4u), float((q2 & 0xFu) | ( qh       & 0x10u)), -simd_shuffle(m_lane, 4u)), x[4], acc);
    acc = fma(fma(simd_shuffle(d_lane, 5u), float((q2 >> 4)   | ((qh >> 1) & 0x10u)), -simd_shuffle(m_lane, 5u)), x[5], acc);
    acc = fma(fma(simd_shuffle(d_lane, 6u), float((q3 & 0xFu) | ((qh >> 2) & 0x10u)), -simd_shuffle(m_lane, 6u)), x[6], acc);
    acc = fma(fma(simd_shuffle(d_lane, 7u), float((q3 >> 4)   | ((qh >> 3) & 0x10u)), -simd_shuffle(m_lane, 7u)), x[7], acc);
    return acc;
}

static inline float q6_K_s32_dot(device const uchar *p, uint lane, thread const float x[8]) {
    const float d = half_at(p + 208);
    const float sc_lane = (lane < 16u) ? float(((device const char *)(p + 192))[lane]) : 0.0f;
    const uint is = lane >> 4;
    const uint ql0 = uint(p[lane]);
    const uint ql1 = uint(p[32 + lane]);
    const uint ql2 = uint(p[64 + lane]);
    const uint ql3 = uint(p[96 + lane]);
    const uint qh0 = uint(p[128 + lane]);
    const uint qh1 = uint(p[160 + lane]);
    const int q0 = int((ql0 & 0xFu) | ((qh0 & 3u) << 4)) - 32;
    const int q1 = int((ql1 & 0xFu) | (((qh0 >> 2) & 3u) << 4)) - 32;
    const int q2 = int((ql0 >> 4)   | (((qh0 >> 4) & 3u) << 4)) - 32;
    const int q3 = int((ql1 >> 4)   | (((qh0 >> 6) & 3u) << 4)) - 32;
    const int q4 = int((ql2 & 0xFu) | ((qh1 & 3u) << 4)) - 32;
    const int q5 = int((ql3 & 0xFu) | (((qh1 >> 2) & 3u) << 4)) - 32;
    const int q6 = int((ql2 >> 4)   | (((qh1 >> 4) & 3u) << 4)) - 32;
    const int q7 = int((ql3 >> 4)   | (((qh1 >> 6) & 3u) << 4)) - 32;
    float s = 0.0f;
    s = fma(simd_shuffle(sc_lane,  0u + is) * float(q0), x[0], s);
    s = fma(simd_shuffle(sc_lane,  2u + is) * float(q1), x[1], s);
    s = fma(simd_shuffle(sc_lane,  4u + is) * float(q2), x[2], s);
    s = fma(simd_shuffle(sc_lane,  6u + is) * float(q3), x[3], s);
    s = fma(simd_shuffle(sc_lane,  8u + is) * float(q4), x[4], s);
    s = fma(simd_shuffle(sc_lane, 10u + is) * float(q5), x[5], s);
    s = fma(simd_shuffle(sc_lane, 12u + is) * float(q6), x[6], s);
    s = fma(simd_shuffle(sc_lane, 14u + is) * float(q7), x[7], s);
    return d * s;
}

// LDS-LUT variants for grouped MoE kernels (avoids RDNA1 constant K-cache waterfall).
static inline float iq2_xs_dot8_lds(device const uchar *p, uint i, float4 x0, float4 x1,
                                    threadgroup const ulong *lut) {
    device const ushort *qs = (device const ushort *)(p + 2);
    device const uchar *scales = p + 2 + QK_K / 8 * 2;
    const uint ib32 = i >> 5, l = (i & 31) >> 3;
    const float db = half_at(p) *
        (0.5f + float((l < 2) ? (scales[ib32] & 0xf) : (scales[ib32] >> 4))) * 0.25f;
    const uint q = qs[4 * ib32 + l];
    const ulong grid = lut[q & 511];
    const uint s7 = q >> 9;
    const uint s = s7 | ((popcount(s7) & 1u) << 7);
    return db * (dot(u8x4(uint(grid)),       flip_sgn4(x0, s, uint4(31, 30, 29, 28))) +
                 dot(u8x4(uint(grid >> 32)), flip_sgn4(x1, s, uint4(27, 26, 25, 24))));
}

static inline float iq2_s_dot8_lds(device const uchar *p, uint i, float4 x0, float4 x1,
                                   threadgroup const ulong *lut) {
    device const uchar *qs = p + 2;
    device const uchar *qh = p + 2 + QK_K / 4;
    device const uchar *signs = qs + QK_K / 8;
    device const uchar *scales = p + 2 + QK_K / 4 + QK_K / 32;
    const uint ib32 = i >> 5, l = (i & 31) >> 3;
    const float db = half_at(p) *
        (0.5f + float((l < 2) ? (scales[ib32] & 0xf) : (scales[ib32] >> 4))) * 0.25f;
    const uint gi = uint(qs[ib32 * 4 + l]) | ((uint(qh[ib32]) << (8 - 2 * l)) & 0x300);
    const ulong grid = lut[gi];
    const uint s = signs[ib32 * 4 + l];
    return db * (dot(u8x4(uint(grid)),       flip_sgn4(x0, s, uint4(31, 30, 29, 28))) +
                 dot(u8x4(uint(grid >> 32)), flip_sgn4(x1, s, uint4(27, 26, 25, 24))));
}

static inline float iq3_xxs_dot8_lds(device const uchar *p, uint i, float4 x0, float4 x1,
                                     threadgroup const uint *lut) {
    device const uchar *qs = p + 2;
    device const uchar *ss = qs + QK_K / 4;
    const uint ib32 = i >> 5, l = (i & 31) >> 3;
    const uint aux32 = w32_at((device const ushort *)(ss + 4 * ib32));
    const float db = half_at(p) * (0.5f + float(aux32 >> 28)) * 0.5f;
    const uint s7 = (aux32 >> (7 * l)) & 127u;
    const uint s = s7 | ((popcount(s7) & 1u) << 7);
    const uint g1 = lut[qs[ib32 * 8 + 2 * l + 0]];
    const uint g2 = lut[qs[ib32 * 8 + 2 * l + 1]];
    return db * (dot(u8x4(g1), flip_sgn4(x0, s, uint4(31, 30, 29, 28))) +
                 dot(u8x4(g2), flip_sgn4(x1, s, uint4(27, 26, 25, 24))));
}

// Helper to decode 8 consecutive weights into (w0, w1) for reuse across T tokens
// in matvec_multi.
static inline void decode8_vec(uint type, device const uchar *q, uint i,
                               thread float4 &w0, thread float4 &w1) {
    if (type == 17) {
        device const ushort *qs = (device const ushort *)(q + 2);
        device const uchar *scales = q + 2 + QK_K / 8 * 2;
        const uint ib32 = i >> 5, l = (i & 31) >> 3;
        const float db = half_at(q) *
            (0.5f + float((l < 2) ? (scales[ib32] & 0xf) : (scales[ib32] >> 4))) * 0.25f;
        const uint qv = qs[4 * ib32 + l];
        const ulong grid = iq2xs_grid[qv & 511];
        const uint s7 = qv >> 9;
        const uint s = s7 | ((popcount(s7) & 1u) << 7);
        w0 = (db * u8x4(uint(grid)))       * sgn4(s, uint4(1, 2, 4, 8));
        w1 = (db * u8x4(uint(grid >> 32))) * sgn4(s, uint4(16, 32, 64, 128));
    } else if (type == 22) {
        device const uchar *qs = q + 2;
        device const uchar *qh = q + 2 + QK_K / 4;
        device const uchar *signs = qs + QK_K / 8;
        device const uchar *scales = q + 2 + QK_K / 4 + QK_K / 32;
        const uint ib32 = i >> 5, l = (i & 31) >> 3;
        const float db = half_at(q) *
            (0.5f + float((l < 2) ? (scales[ib32] & 0xf) : (scales[ib32] >> 4))) * 0.25f;
        const uint gi = uint(qs[ib32 * 4 + l]) | ((uint(qh[ib32]) << (8 - 2 * l)) & 0x300);
        const ulong grid = iq2s_grid[gi];
        const uint s = signs[ib32 * 4 + l];
        w0 = (db * u8x4(uint(grid)))       * sgn4(s, uint4(1, 2, 4, 8));
        w1 = (db * u8x4(uint(grid >> 32))) * sgn4(s, uint4(16, 32, 64, 128));
    } else if (type == 18) {
        device const uchar *qs = q + 2;
        device const uchar *ss = qs + QK_K / 4;
        const uint ib32 = i >> 5, l = (i & 31) >> 3;
        const uint aux32 = w32_at((device const ushort *)(ss + 4 * ib32));
        const float db = half_at(q) * (0.5f + float(aux32 >> 28)) * 0.5f;
        const uint s7 = (aux32 >> (7 * l)) & 127u;
        const uint s = s7 | ((popcount(s7) & 1u) << 7);
        const uint g1 = iq3xxs_grid[qs[ib32 * 8 + 2 * l + 0]];
        const uint g2 = iq3xxs_grid[qs[ib32 * 8 + 2 * l + 1]];
        w0 = (db * u8x4(g1)) * sgn4(s, uint4(1, 2, 4, 8));
        w1 = (db * u8x4(g2)) * sgn4(s, uint4(16, 32, 64, 128));
    } else if (type == 12) {
        const uint j = i >> 6, e = i & 63, l = e & 31, hf = e >> 5;
        uchar sc, mm;
        get_scale_min_k4(2 * j + hf, q + 4, &sc, &mm);
        const float d1 = half_at(q) * float(sc);
        const float m1 = half_at(q + 2) * float(mm);
        device const ushort *qs = (device const ushort *)(q + 16 + j * 32 + l);
        const uint nib = hf * 4;
        const uint va = (w32_at(qs)     >> nib) & 0x0F0F0F0Fu;
        const uint vb = (w32_at(qs + 2) >> nib) & 0x0F0F0F0Fu;
        w0 = d1 * u8x4(va) - m1;
        w1 = d1 * u8x4(vb) - m1;
    } else if (type == 13) {
        const uint j = i >> 6, e = i & 63, l = e & 31, hf = e >> 5;
        uchar sc, mm;
        get_scale_min_k4(2 * j + hf, q + 4, &sc, &mm);
        const float d1 = half_at(q) * float(sc);
        const float m1 = half_at(q + 2) * float(mm);
        device const ushort *qh = (device const ushort *)(q + 16 + l);
        device const ushort *qs = (device const ushort *)(q + 48 + j * 32 + l);
        const uint nib = hf * 4, hb = 2 * j + hf;
        const uint va = ((w32_at(qs)     >> nib) & 0x0F0F0F0Fu) | (((w32_at(qh)     >> hb) & 0x01010101u) << 4);
        const uint vb = ((w32_at(qs + 2) >> nib) & 0x0F0F0F0Fu) | (((w32_at(qh + 2) >> hb) & 0x01010101u) << 4);
        w0 = d1 * u8x4(va) - m1;
        w1 = d1 * u8x4(vb) - m1;
    } else {   // type == 14 (Q6_K)
        const uint n128 = i >> 7, e = i & 127;
        const uint grp = e >> 5, l = e & 31;
        device const ushort *ql = (device const ushort *)(q + n128 * 64 + l + (grp & 1) * 32);
        device const ushort *qh = (device const ushort *)(q + 128 + n128 * 32 + l);
        const float scale = half_at(q + 208) *
                            float(((device const char *)(q + 192))[n128 * 8 + (l >> 4) + 2 * grp]);
        const uint nib = (grp >> 1) * 4, shift = 2 * grp;
        const uint qa = ((w32_at(ql)     >> nib) & 0x0F0F0F0Fu) | (((w32_at(qh)     >> shift) & 0x03030303u) << 4);
        const uint qb = ((w32_at(ql + 2) >> nib) & 0x0F0F0F0Fu) | (((w32_at(qh + 2) >> shift) & 0x03030303u) << 4);
        w0 = scale * (u8x4(qa) - 32.0f);
        w1 = scale * (u8x4(qb) - 32.0f);
    }
}

// One lane's partial dot product of a weight row with x, over blocks
// b0, b0+bstep, ... < nb. Shared by matvec, matvec_group and matvec_sw so the
// quant branches exist once.
static inline float mv_acc(uint type_arg, device const uchar *p, device const float *x,
                           uint n_in, uint lane, uint b0, uint bstep) {
    const uint type = (mv_type_fc != 0xFFu) ? mv_type_fc : type_arg;
    float acc = 0.0f;
    if (type == 8 && n_in % 256 == 0 && !mv_scalar) {
        // Q8_0, 8 blocks of 32 per simdgroup step: 4 lanes per block, 8
        // consecutive int8 weights per lane read as one 64-bit load (blocks
        // are 34 bytes, so only 2-byte aligned), x as two float4.
        const uint n8 = n_in / 256, sub = lane & 3;
        for (uint b = b0; b < n8; b += bstep) {
            const uint bi = b * 8 + (lane >> 2);
            device const uchar *q = p + (ulong)bi * 34;
            const uint2 qv = u32x2_at(q + 2 + sub * 8);
            device const float4 *x4 = (device const float4 *)(x + bi * 32 + sub * 8);
            if (mv_h16) {
                const float s = float(dot(half4(as_type<char4>(qv.x)), half4(x4[0]))) +
                                float(dot(half4(as_type<char4>(qv.y)), half4(x4[1])));
                acc += half_at(q) * s;
            } else {
                const float4 w0 = float4(as_type<char4>(qv.x));
                const float4 w1 = float4(as_type<char4>(qv.y));
                acc += half_at(q) * (dot(w0, x4[0]) + dot(w1, x4[1]));
            }
        }
    } else if (type == 0 && n_in % 128 == 0 && !mv_scalar) {
        // F32, 4 consecutive weights per lane (rows are 4-byte aligned)
        device const packed_float4 *w4 = (device const packed_float4 *)p;
        device const float4 *x4 = (device const float4 *)x;
        for (uint b = b0 * 32 + lane; b < n_in / 4; b += 32 * bstep) acc += dot(float4(w4[b]), x4[b]);
    } else if (type == 1 && n_in % 256 == 0 && !mv_scalar) {
        // F16: 8 consecutive values per lane as two packed_half4 (2-byte aligned)
        const uint nb = n_in / 256;
        for (uint b = b0; b < nb; b += bstep) {
            device const packed_half4 *w4 = (device const packed_half4 *)(p + (ulong)b * 512 + lane * 16);
            device const float4 *x4 = (device const float4 *)(x + b * 256 + lane * 8);
            acc += dot(float4(half4(w4[0])), x4[0]) + dot(float4(half4(w4[1])), x4[1]);
        }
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
    } else if (type == 20 && n_in % 256 == 0 && !mv_scalar) {
        // IQ4_NL, 8 blocks of 32 per step: 4 lanes per block, 8 weights/lane.
        const uint n8 = n_in / 256, sub = lane & 3, hi = sub >> 1, qoff = (sub & 1) * 8;
        const uint shift = hi * 4;
        for (uint b = b0; b < n8; b += bstep) {
            const uint bi = b * 8 + (lane >> 2);
            device const uchar *q = p + (ulong)bi * 18;
            device const uchar *qs = q + 2 + qoff;
            device const float4 *x4 = (device const float4 *)(x + bi * 32 + sub * 8);
            const float4 w0 = float4(kvalues_iq4nl[(qs[0] >> shift) & 0xF],
                                     kvalues_iq4nl[(qs[1] >> shift) & 0xF],
                                     kvalues_iq4nl[(qs[2] >> shift) & 0xF],
                                     kvalues_iq4nl[(qs[3] >> shift) & 0xF]);
            const float4 w1 = float4(kvalues_iq4nl[(qs[4] >> shift) & 0xF],
                                     kvalues_iq4nl[(qs[5] >> shift) & 0xF],
                                     kvalues_iq4nl[(qs[6] >> shift) & 0xF],
                                     kvalues_iq4nl[(qs[7] >> shift) & 0xF]);
            acc += half_at(q) * (dot(w0, x4[0]) + dot(w1, x4[1]));
        }
    } else if (type == 0 || type == 1 || type == 30) {
        for (uint b = b0 * 32; b < n_in; b += 32 * bstep) {
            const uint e = b + lane;
            acc += elem_val(type, p, e) * x[e];
        }
    } else if (type == 8) {
        const uint nb = n_in / QK8_0;
        for (uint b = b0; b < nb; b += bstep) acc += q8_0_val(p + (ulong)b * 34, lane) * x[b * QK8_0 + lane];
    } else if (type == 20) {
        const uint nb = n_in / QK4_NL;
        for (uint b = b0; b < nb; b += bstep) acc += iq4_nl_val(p + (ulong)b * 18, lane) * x[b * QK4_NL + lane];
    } else if ((type == 12 || type == 13 || type == 14) && mv_s32 && !mv_scalar) {
        const uint nb = n_in / QK_K;
        const uint bb = (type == 12) ? 144 : (type == 13) ? 176 : 210;
        for (uint b = b0; b < nb; b += bstep) {
            device const uchar *q = p + (ulong)b * bb;
            device const float *xb = x + b * QK_K + lane;
            float xv[8];
            for (uint k = 0; k < 8; k++) xv[k] = xb[k * 32u];
            if (type == 12)      acc += q4_K_s32_dot(q, lane, xv);
            else if (type == 13) acc += q5_K_s32_dot(q, lane, xv);
            else                 acc += q6_K_s32_dot(q, lane, xv);
        }
    } else if ((type == 12 || type == 13 || type == 14 || type == 17 || type == 18 || type == 22) && !mv_scalar) {
        // vectorized decoders; x + lane*8 is 32-byte aligned (host asserts
        // a 16-byte aligned x offset, n_in % 256 == 0)
        const uint nb = n_in / QK_K;
        const uint bb = (type == 12) ? 144 : (type == 13) ? 176 : (type == 14) ? 210
                      : (type == 17) ? 74  : (type == 18) ? 98  : 82;
        for (uint b = b0; b < nb; b += bstep) {
            device const uchar *q = p + (ulong)b * bb;
            device const float4 *x4 = (device const float4 *)(x + b * QK_K + lane * 8);
            const float4 x0 = x4[0], x1 = x4[1];
            const half4 hx0 = half4(x0), hx1 = half4(x1);
            const float sum_x = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
            if (type == 17)      acc += iq2_xs_dot8(q, lane * 8, x0, x1, hx0, hx1, sum_x);
            else if (type == 22) acc += iq2_s_dot8(q, lane * 8, x0, x1, hx0, hx1, sum_x);
            else if (type == 18) acc += iq3_xxs_dot8(q, lane * 8, x0, x1, hx0, hx1, sum_x);
            else if (type == 12) acc += q4_K_dot8_sx(q, lane * 8, x0, x1, hx0, hx1, sum_x);
            else if (type == 13) acc += q5_K_dot8_sx(q, lane * 8, x0, x1, hx0, hx1, sum_x);
            else                 acc += q6_K_dot8_sx(q, lane * 8, x0, x1, hx0, hx1, sum_x);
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

// Multi-row matvec: each warp computes MV_ROWS_R output rows against the same
// x block, x held in registers. Every row would otherwise re-read the whole x
// from memory (the streaming weights evict it from L2): for a 2048-wide row of
// Q5_K, x is 8 KiB against 1.4 KiB of weights, so x traffic dominates. One x
// load now serves R rows. K-quant types only (QK_K blocks), chosen by the host.
#define MV_ROWS_R 8

kernel void matvec_rows(device const uchar *w  [[buffer(0)]],
                        device const float *x  [[buffer(1)]],
                        device float       *y  [[buffer(2)]],
                        constant uint      &type_arg  [[buffer(3)]],
                        constant uint      &n_in      [[buffer(4)]],
                        constant uint      &n_out     [[buffer(5)]],
                        constant ulong     &row_bytes [[buffer(6)]],
                        uint tg   [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint warp [[simdgroup_index_in_threadgroup]],
                        uint nw   [[simdgroups_per_threadgroup]]) {
    const uint type = (mv_type_fc != 0xFFu) ? mv_type_fc : type_arg;
    const uint row0 = (tg * nw + warp) * MV_ROWS_R;
    if (row0 >= n_out) return;
    float acc[MV_ROWS_R];
    for (uint r = 0; r < MV_ROWS_R; r++) acc[r] = 0.0f;
    const uint nb = n_in / QK_K;
    // One x load (+ hoisted sum_x & half4 cast) per block across R rows.
#define MV_ROWS_S32(DOTS, BB)                                                 \
    for (uint b = 0; b < nb; b++) {                                           \
        device const float *xb = x + b * QK_K + lane;                         \
        float xv[8];                                                          \
        for (uint k = 0; k < 8; k++) xv[k] = xb[k * 32u];                     \
        for (uint r = 0; r < MV_ROWS_R; r++) {                                \
            const uint row = row0 + r;                                        \
            if (row >= n_out) break;                                          \
            acc[r] += DOTS(w + (ulong)row * row_bytes + (ulong)b * BB,        \
                           lane, xv);                                         \
        }                                                                     \
    }
#define MV_ROWS_LOOP(DOT8, BB)                                                \
    for (uint b = 0; b < nb; b++) {                                           \
        device const float4 *x4 = (device const float4 *)(x + b * QK_K + lane * 8); \
        const float4 x0 = x4[0], x1 = x4[1];                                  \
        const half4 hx0 = half4(x0), hx1 = half4(x1);                         \
        const float sum_x = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w); \
        for (uint r = 0; r < MV_ROWS_R; r++) {                                \
            const uint row = row0 + r;                                        \
            if (row >= n_out) break;                                          \
            acc[r] += DOT8(w + (ulong)row * row_bytes + (ulong)b * BB,        \
                           lane * 8, x0, x1, hx0, hx1, sum_x);                \
        }                                                                    \
    }
    if (mv_s32 && type == 14)      MV_ROWS_S32(q6_K_s32_dot, 210)
    else if (mv_s32 && type == 13) MV_ROWS_S32(q5_K_s32_dot, 176)
    else if (mv_s32 && type == 12) MV_ROWS_S32(q4_K_s32_dot, 144)
    else if (type == 14)           MV_ROWS_LOOP(q6_K_dot8_sx, 210)
    else if (type == 13)           MV_ROWS_LOOP(q5_K_dot8_sx, 176)
    else if (type == 12)           MV_ROWS_LOOP(q4_K_dot8_sx, 144)
    else if (type == 17)           MV_ROWS_LOOP(iq2_xs_dot8, 74)
    else if (type == 18)           MV_ROWS_LOOP(iq3_xxs_dot8, 98)
    else if (type == 22)           MV_ROWS_LOOP(iq2_s_dot8, 82)
#undef MV_ROWS_S32
#undef MV_ROWS_LOOP
    for (uint r = 0; r < MV_ROWS_R; r++) {
        const uint row = row0 + r;
        if (row >= n_out) break;
        const float s = simd_sum(acc[r]);
        if (lane == 0) y[row] = s;
    }
}

// 4-row-per-warp matvec: 4 warps/TG (128 threads), 16 rows/TG.
// Supports K-quants, IQ quants, Q8_0 (n_in % 256 == 0) and F32 (n_in % 128 == 0).
#define MV_ROWS4_R 4

kernel void matvec_rows4(device const uchar *w         [[buffer(0)]],
                         device const float *x         [[buffer(1)]],
                         device float       *y         [[buffer(2)]],
                         constant uint      &type_arg  [[buffer(3)]],
                         constant uint      &n_in      [[buffer(4)]],
                         constant uint      &n_out     [[buffer(5)]],
                         constant ulong     &row_bytes [[buffer(6)]],
                         uint tg   [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint warp [[simdgroup_index_in_threadgroup]],
                         uint nw   [[simdgroups_per_threadgroup]]) {
    const uint type = (mv_type_fc != 0xFFu) ? mv_type_fc : type_arg;
    const uint row0 = (tg * nw + warp) * MV_ROWS4_R;
    if (row0 >= n_out) return;
    float acc[MV_ROWS4_R] = { 0.0f, 0.0f, 0.0f, 0.0f };
    if (type == 0) {
        device const float4 *x4 = (device const float4 *)x;
        const uint n4 = n_in / 4;
        for (uint b = lane; b < n4; b += 32) {
            const float4 xv = x4[b];
            for (uint r = 0; r < MV_ROWS4_R; r++) {
                const uint row = row0 + r;
                if (row >= n_out) break;
                device const packed_float4 *w4 = (device const packed_float4 *)(w + (ulong)row * row_bytes);
                acc[r] += dot(float4(w4[b]), xv);
            }
        }
    } else if (type == 8) {
        const uint n8 = n_in / 256, sub = lane & 3, lhi = lane >> 2;
        for (uint b = 0; b < n8; b++) {
            const uint bi = b * 8 + lhi;
            device const float4 *x4 = (device const float4 *)(x + bi * 32 + sub * 8);
            const float4 x0 = x4[0], x1 = x4[1];
            const half4 hx0 = half4(x0), hx1 = half4(x1);
            for (uint r = 0; r < MV_ROWS4_R; r++) {
                const uint row = row0 + r;
                if (row >= n_out) break;
                device const uchar *q = w + (ulong)row * row_bytes + (ulong)bi * 34;
                const uint2 qv = u32x2_at(q + 2 + sub * 8);
                if (mv_h16) {
                    const float s = float(dot(half4(as_type<char4>(qv.x)), hx0)) +
                                    float(dot(half4(as_type<char4>(qv.y)), hx1));
                    acc[r] += half_at(q) * s;
                } else {
                    acc[r] += half_at(q) * (dot(float4(as_type<char4>(qv.x)), x0) +
                                            dot(float4(as_type<char4>(qv.y)), x1));
                }
            }
        }
    } else {
        const uint nb = n_in / QK_K;
#define MV_ROWS4_S32(DOTS, BB)                                                 \
    for (uint b = 0; b < nb; b++) {                                            \
        device const float *xb = x + b * QK_K + lane;                          \
        float xv[8];                                                           \
        for (uint k = 0; k < 8; k++) xv[k] = xb[k * 32u];                      \
        for (uint r = 0; r < MV_ROWS4_R; r++) {                                \
            const uint row = row0 + r;                                         \
            if (row >= n_out) break;                                           \
            acc[r] += DOTS(w + (ulong)row * row_bytes + (ulong)b * BB,         \
                           lane, xv);                                          \
        }                                                                      \
    }
#define MV_ROWS4_LOOP(DOT8, BB)                                                \
    for (uint b = 0; b < nb; b++) {                                            \
        device const float4 *x4 = (device const float4 *)(x + b * QK_K + lane * 8); \
        const float4 x0 = x4[0], x1 = x4[1];                                   \
        const half4 hx0 = half4(x0), hx1 = half4(x1);                          \
        const float sum_x = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w); \
        for (uint r = 0; r < MV_ROWS4_R; r++) {                                \
            const uint row = row0 + r;                                         \
            if (row >= n_out) break;                                           \
            acc[r] += DOT8(w + (ulong)row * row_bytes + (ulong)b * BB,         \
                           lane * 8, x0, x1, hx0, hx1, sum_x);                 \
        }                                                                      \
    }
        if (mv_s32 && type == 14)      MV_ROWS4_S32(q6_K_s32_dot, 210)
        else if (mv_s32 && type == 13) MV_ROWS4_S32(q5_K_s32_dot, 176)
        else if (mv_s32 && type == 12) MV_ROWS4_S32(q4_K_s32_dot, 144)
        else if (type == 14)           MV_ROWS4_LOOP(q6_K_dot8_sx, 210)
        else if (type == 13)           MV_ROWS4_LOOP(q5_K_dot8_sx, 176)
        else if (type == 12)           MV_ROWS4_LOOP(q4_K_dot8_sx, 144)
        else if (type == 17)           MV_ROWS4_LOOP(iq2_xs_dot8, 74)
        else if (type == 18)           MV_ROWS4_LOOP(iq3_xxs_dot8, 98)
        else if (type == 22)           MV_ROWS4_LOOP(iq2_s_dot8, 82)
#undef MV_ROWS4_S32
#undef MV_ROWS4_LOOP
    }
    for (uint r = 0; r < MV_ROWS4_R; r++) {
        const uint row = row0 + r;
        if (row >= n_out) break;
        const float s = simd_sum(acc[r]);
        if (lane == 0) y[row] = s;
    }
}

// Fused routed-expert gate + up + silu_mul: 2 rows/warp, 4 warps/TG (8 rows/TG),
// zero LDS preload (direct constant L1 cache + mv_type_fc + mv_h16).
// Single struct argument at buffer(3) (AMD driver drops setBytes > index 7).
typedef struct {
    ulong off_g[8];
    ulong off_u[8];
    uint  type;
    uint  n_in;
    uint  n_out;
    uint  n_exp;
    ulong row_bytes;
} mv_group_glu_args;

kernel void matvec_group_glu(device const uchar          *w    [[buffer(0)]],
                             device const float          *x    [[buffer(1)]],
                             device float                *y    [[buffer(2)]],
                             constant mv_group_glu_args  &args [[buffer(3)]],
                             uint tg   [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint warp [[simdgroup_index_in_threadgroup]]) {
    const uint type = (mv_type_fc != 0xFFu) ? mv_type_fc : args.type;
    const uint row_tgs = (args.n_out + 7u) / 8u;
    const uint g = tg / row_tgs;
    const uint row0 = (tg % row_tgs) * 8u + warp * 2u;
    if (g >= args.n_exp || row0 >= args.n_out) return;

    device const uchar *wg = w + args.off_g[g];
    device const uchar *wu = w + args.off_u[g];
    const uint nb = args.n_in / QK_K;
    float ag[2] = { 0.0f, 0.0f };
    float au[2] = { 0.0f, 0.0f };

#define GLU_LOOP(DOT8, BB)                                                     \
    for (uint b = 0; b < nb; b++) {                                            \
        device const float4 *x4 = (device const float4 *)(x + b * QK_K + lane * 8); \
        const float4 x0 = x4[0], x1 = x4[1];                                   \
        const half4 hx0 = half4(x0), hx1 = half4(x1);                          \
        const float sum_x = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w); \
        for (uint r = 0; r < 2u; r++) {                                        \
            const uint row = row0 + r;                                         \
            if (row >= args.n_out) break;                                      \
            const ulong ro = (ulong)row * args.row_bytes + (ulong)b * BB;      \
            ag[r] += DOT8(wg + ro, lane * 8, x0, x1, hx0, hx1, sum_x);         \
            au[r] += DOT8(wu + ro, lane * 8, x0, x1, hx0, hx1, sum_x);         \
        }                                                                      \
    }
    if (type == 17)      GLU_LOOP(iq2_xs_dot8, 74)
    else if (type == 22) GLU_LOOP(iq2_s_dot8, 82)
    else if (type == 18) GLU_LOOP(iq3_xxs_dot8, 98)
    else if (type == 12) GLU_LOOP(q4_K_dot8_sx, 144)
    else if (type == 13) GLU_LOOP(q5_K_dot8_sx, 176)
    else if (type == 14) GLU_LOOP(q6_K_dot8_sx, 210)
    else if (type == 8) {
        const uint n8 = args.n_in / 256u, sub = lane & 3u, lhi = lane >> 2u;
        for (uint b = 0; b < n8; b++) {
            const uint bi = b * 8u + lhi;
            device const float4 *x4 = (device const float4 *)(x + bi * 32u + sub * 8u);
            const float4 x0 = x4[0], x1 = x4[1];
            const half4 hx0 = half4(x0), hx1 = half4(x1);
            for (uint r = 0; r < 2u; r++) {
                const uint row = row0 + r;
                if (row >= args.n_out) break;
                const ulong ro = (ulong)row * args.row_bytes + (ulong)bi * 34ul;
                const uint2 qgv = u32x2_at(wg + ro + 2ul + sub * 8u);
                const uint2 quv = u32x2_at(wu + ro + 2ul + sub * 8u);
                if (mv_h16) {
                    ag[r] += half_at(wg + ro) * (float(dot(half4(as_type<char4>(qgv.x)), hx0)) +
                                                 float(dot(half4(as_type<char4>(qgv.y)), hx1)));
                    au[r] += half_at(wu + ro) * (float(dot(half4(as_type<char4>(quv.x)), hx0)) +
                                                 float(dot(half4(as_type<char4>(quv.y)), hx1)));
                } else {
                    ag[r] += half_at(wg + ro) * (dot(float4(as_type<char4>(qgv.x)), x0) +
                                                 dot(float4(as_type<char4>(qgv.y)), x1));
                    au[r] += half_at(wu + ro) * (dot(float4(as_type<char4>(quv.x)), x0) +
                                                 dot(float4(as_type<char4>(quv.y)), x1));
                }
            }
        }
    }
#undef GLU_LOOP

    for (uint r = 0; r < 2u; r++) {
        const uint row = row0 + r;
        if (row >= args.n_out) break;
        const float gv = simd_sum(ag[r]);
        const float uv = simd_sum(au[r]);
        if (lane == 0u) y[(ulong)g * args.n_out + row] = (gv / (1.0f + exp(-gv))) * uv;
    }
}

// Fused routed-expert down projection + weighted accumulate: 1 row/warp,
// 4 warps/TG (4 rows/TG -> 512 TGs for n_out=2048), zero LDS preload.
typedef struct {
    ulong off[8];
    float probs[8];
    uint  type;
    uint  n_in;
    uint  n_out;
    uint  n_exp;
    uint  accum;
    ulong row_bytes;
} mv_group_down_args;

kernel void matvec_group_down_accum(device const uchar          *w    [[buffer(0)]],
                                    device const float          *x    [[buffer(1)]],
                                    device float                *moe  [[buffer(2)]],
                                    constant mv_group_down_args &args [[buffer(3)]],
                                    uint tg   [[threadgroup_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint warp [[simdgroup_index_in_threadgroup]]) {
    const uint type = (mv_type_fc != 0xFFu) ? mv_type_fc : args.type;
    const uint row = tg * 4u + warp;
    if (row >= args.n_out) return;

    const uint nb = args.n_in / QK_K;
    float out_acc = 0.0f;

    for (uint g = 0; g < args.n_exp; g++) {
        device const uchar *wd = w + args.off[g] + (ulong)row * args.row_bytes;
        device const float *xg = x + (ulong)g * args.n_in;
        float ea = 0.0f;
#define DOWN_LOOP(DOT8, BB)                                                    \
    for (uint b = 0; b < nb; b++) {                                            \
        device const float4 *x4 = (device const float4 *)(xg + b * QK_K + lane * 8); \
        const float4 x0 = x4[0], x1 = x4[1];                                   \
        const half4 hx0 = half4(x0), hx1 = half4(x1);                          \
        const float sum_x = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w); \
        ea += DOT8(wd + (ulong)b * BB, lane * 8, x0, x1, hx0, hx1, sum_x);     \
    }
        if (type == 17)      DOWN_LOOP(iq2_xs_dot8, 74)
        else if (type == 22) DOWN_LOOP(iq2_s_dot8, 82)
        else if (type == 18) DOWN_LOOP(iq3_xxs_dot8, 98)
        else if (type == 12) DOWN_LOOP(q4_K_dot8_sx, 144)
        else if (type == 13) DOWN_LOOP(q5_K_dot8_sx, 176)
        else if (type == 14) DOWN_LOOP(q6_K_dot8_sx, 210)
        else if (type == 8) {
            const uint n8 = args.n_in / 256u, sub = lane & 3u, lhi = lane >> 2u;
            for (uint b = 0; b < n8; b++) {
                const uint bi = b * 8u + lhi;
                device const float4 *x4 = (device const float4 *)(xg + bi * 32u + sub * 8u);
                const float4 x0 = x4[0], x1 = x4[1];
                device const uchar *q = wd + (ulong)bi * 34ul;
                const uint2 qv = u32x2_at(q + 2ul + sub * 8u);
                if (mv_h16) {
                    ea += half_at(q) * (float(dot(half4(as_type<char4>(qv.x)), half4(x0))) +
                                        float(dot(half4(as_type<char4>(qv.y)), half4(x1))));
                } else {
                    ea += half_at(q) * (dot(float4(as_type<char4>(qv.x)), x0) +
                                        dot(float4(as_type<char4>(qv.y)), x1));
                }
            }
        }
#undef DOWN_LOOP
        out_acc += args.probs[g] * simd_sum(ea);
    }

    if (lane == 0u) {
        if (args.accum) moe[row] += out_acc;
        else            moe[row]  = out_acc;
    }
}

// Fused shared-expert gate + up + silu_mul from two separate weight buffers.
// 4 warps/TG (128 threads), 2 rows/warp (8 rows/TG). Exact 8 buffer slots (0..7).
kernel void matvec_glu_pair(device const uchar *wg        [[buffer(0)]],
                            device const uchar *wu        [[buffer(1)]],
                            device const float *x         [[buffer(2)]],
                            device float       *y         [[buffer(3)]],
                            constant uint      &type_arg  [[buffer(4)]],
                            constant uint      &n_in      [[buffer(5)]],
                            constant uint      &n_out     [[buffer(6)]],
                            constant ulong     &row_bytes [[buffer(7)]],
                            uint tg   [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint warp [[simdgroup_index_in_threadgroup]]) {
    const uint type = (mv_type_fc != 0xFFu) ? mv_type_fc : type_arg;
    const uint row0 = tg * 8u + warp * 2u;
    if (row0 >= n_out) return;

    float ag[2] = { 0.0f, 0.0f };
    float au[2] = { 0.0f, 0.0f };
    if (type == 8) {
        const uint n8 = n_in / 256u, sub = lane & 3u, lhi = lane >> 2u;
        for (uint b = 0; b < n8; b++) {
            const uint bi = b * 8u + lhi;
            device const float4 *x4 = (device const float4 *)(x + bi * 32u + sub * 8u);
            const float4 x0 = x4[0], x1 = x4[1];
            const half4 hx0 = half4(x0), hx1 = half4(x1);
            for (uint r = 0; r < 2u; r++) {
                const uint row = row0 + r;
                if (row >= n_out) break;
                const ulong ro = (ulong)row * row_bytes + (ulong)bi * 34ul;
                const uint2 qgv = u32x2_at(wg + ro + 2ul + sub * 8u);
                const uint2 quv = u32x2_at(wu + ro + 2ul + sub * 8u);
                if (mv_h16) {
                    ag[r] += half_at(wg + ro) * (float(dot(half4(as_type<char4>(qgv.x)), hx0)) +
                                                 float(dot(half4(as_type<char4>(qgv.y)), hx1)));
                    au[r] += half_at(wu + ro) * (float(dot(half4(as_type<char4>(quv.x)), hx0)) +
                                                 float(dot(half4(as_type<char4>(quv.y)), hx1)));
                } else {
                    ag[r] += half_at(wg + ro) * (dot(float4(as_type<char4>(qgv.x)), x0) +
                                                 dot(float4(as_type<char4>(qgv.y)), x1));
                    au[r] += half_at(wu + ro) * (dot(float4(as_type<char4>(quv.x)), x0) +
                                                 dot(float4(as_type<char4>(quv.y)), x1));
                }
            }
        }
    } else {
        const uint nb = n_in / QK_K;
#define PAIR_S32(DOTS, BB)                                                     \
    for (uint b = 0; b < nb; b++) {                                            \
        device const float *xb = x + b * QK_K + lane;                          \
        float xv[8];                                                           \
        for (uint k = 0; k < 8; k++) xv[k] = xb[k * 32u];                      \
        for (uint r = 0; r < 2u; r++) {                                        \
            const uint row = row0 + r;                                         \
            if (row >= n_out) break;                                           \
            const ulong ro = (ulong)row * row_bytes + (ulong)b * BB;           \
            ag[r] += DOTS(wg + ro, lane, xv);                                  \
            au[r] += DOTS(wu + ro, lane, xv);                                  \
        }                                                                      \
    }
#define PAIR_LOOP(DOT8, BB)                                                    \
    for (uint b = 0; b < nb; b++) {                                            \
        device const float4 *x4 = (device const float4 *)(x + b * QK_K + lane * 8); \
        const float4 x0 = x4[0], x1 = x4[1];                                   \
        const half4 hx0 = half4(x0), hx1 = half4(x1);                          \
        const float sum_x = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w); \
        for (uint r = 0; r < 2u; r++) {                                        \
            const uint row = row0 + r;                                         \
            if (row >= n_out) break;                                           \
            const ulong ro = (ulong)row * row_bytes + (ulong)b * BB;           \
            ag[r] += DOT8(wg + ro, lane * 8, x0, x1, hx0, hx1, sum_x);         \
            au[r] += DOT8(wu + ro, lane * 8, x0, x1, hx0, hx1, sum_x);         \
        }                                                                      \
    }
        if (mv_s32 && type == 14)      PAIR_S32(q6_K_s32_dot, 210)
        else if (mv_s32 && type == 13) PAIR_S32(q5_K_s32_dot, 176)
        else if (mv_s32 && type == 12) PAIR_S32(q4_K_s32_dot, 144)
        else if (type == 14)           PAIR_LOOP(q6_K_dot8_sx, 210)
        else if (type == 13)           PAIR_LOOP(q5_K_dot8_sx, 176)
        else if (type == 12)           PAIR_LOOP(q4_K_dot8_sx, 144)
#undef PAIR_S32
#undef PAIR_LOOP
    }

    for (uint r = 0; r < 2u; r++) {
        const uint row = row0 + r;
        if (row >= n_out) break;
        const float gv = simd_sum(ag[r]);
        const float uv = simd_sum(au[r]);
        if (lane == 0u) y[row] = (gv / (1.0f + exp(-gv))) * uv;
    }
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

    if (type == 8 && n_in % 256 == 0 && !mv_scalar) {
        const uint n8 = n_in / 256, sub = lane & 3;
        for (uint b = 0; b < n8; b++) {
            const uint bi = b * 8 + (lane >> 2);
            device const uchar *q = p + (ulong)bi * 34;
            device const ushort *qs = (device const ushort *)(q + 2 + sub * 8);
            const float d = half_at(q);
            const float4 w0 = d * float4(as_type<char4>(w32_at(qs)));
            const float4 w1 = d * float4(as_type<char4>(w32_at(qs + 2)));
            const uint xbase = bi * 32 + sub * 8;
            for (uint t = 0; t < T; t++) {
                device const float4 *x4 = (device const float4 *)(x + (ulong)t * n_in + xbase);
                acc[t] += dot(w0, x4[0]) + dot(w1, x4[1]);
            }
        }
    } else if (type == 0 && n_in % 128 == 0 && !mv_scalar) {
        device const packed_float4 *w4 = (device const packed_float4 *)p;
        const uint n4 = n_in / 4;
        for (uint b = lane; b < n4; b += 32) {
            const float4 wv = float4(w4[b]);
            for (uint t = 0; t < T; t++) {
                device const float4 *x4 = (device const float4 *)(x + (ulong)t * n_in);
                acc[t] += dot(wv, x4[b]);
            }
        }
    } else if (type == 1 && n_in % 256 == 0 && !mv_scalar) {
        const uint nb = n_in / 256;
        for (uint b = 0; b < nb; b++) {
            device const packed_half4 *w4 = (device const packed_half4 *)(p + (ulong)b * 512 + lane * 16);
            const float4 w0 = float4(half4(w4[0]));
            const float4 w1 = float4(half4(w4[1]));
            const uint xbase = b * 256 + lane * 8;
            for (uint t = 0; t < T; t++) {
                device const float4 *x4 = (device const float4 *)(x + (ulong)t * n_in + xbase);
                acc[t] += dot(w0, x4[0]) + dot(w1, x4[1]);
            }
        }
    } else if (type == 30 && n_in % 256 == 0 && !mv_scalar) {
        const uint nb = n_in / 256;
        for (uint b = 0; b < nb; b++) {
            const uint4 q = *(device const uint4 *)(p + (ulong)b * 512 + lane * 16);
            const float4 a = float4(as_type<float>(q.x << 16), as_type<float>(q.x & 0xFFFF0000u),
                                    as_type<float>(q.y << 16), as_type<float>(q.y & 0xFFFF0000u));
            const float4 c = float4(as_type<float>(q.z << 16), as_type<float>(q.z & 0xFFFF0000u),
                                    as_type<float>(q.w << 16), as_type<float>(q.w & 0xFFFF0000u));
            const uint xbase = b * 256 + lane * 8;
            for (uint t = 0; t < T; t++) {
                device const float4 *x4 = (device const float4 *)(x + (ulong)t * n_in + xbase);
                acc[t] += dot(a, x4[0]) + dot(c, x4[1]);
            }
        }
    } else if (type == 20 && n_in % 256 == 0 && !mv_scalar) {
        const uint n8 = n_in / 256, sub = lane & 3, hi = sub >> 1, qoff = (sub & 1) * 8;
        const uint shift = hi * 4;
        for (uint b = 0; b < n8; b++) {
            const uint bi = b * 8 + (lane >> 2);
            device const uchar *q = p + (ulong)bi * 18;
            device const uchar *qs = q + 2 + qoff;
            const float d = half_at(q);
            const float4 w0 = d * float4(kvalues_iq4nl[(qs[0] >> shift) & 0xF],
                                         kvalues_iq4nl[(qs[1] >> shift) & 0xF],
                                         kvalues_iq4nl[(qs[2] >> shift) & 0xF],
                                         kvalues_iq4nl[(qs[3] >> shift) & 0xF]);
            const float4 w1 = d * float4(kvalues_iq4nl[(qs[4] >> shift) & 0xF],
                                         kvalues_iq4nl[(qs[5] >> shift) & 0xF],
                                         kvalues_iq4nl[(qs[6] >> shift) & 0xF],
                                         kvalues_iq4nl[(qs[7] >> shift) & 0xF]);
            const uint xbase = bi * 32 + sub * 8;
            for (uint t = 0; t < T; t++) {
                device const float4 *x4 = (device const float4 *)(x + (ulong)t * n_in + xbase);
                acc[t] += dot(w0, x4[0]) + dot(w1, x4[1]);
            }
        }
    } else if ((type == 12 || type == 13 || type == 14 || type == 17 || type == 18 || type == 22) && !mv_scalar) {
        const uint nb = n_in / QK_K;
        const uint bb = (type == 12) ? 144 : (type == 13) ? 176 : (type == 14) ? 210
                      : (type == 17) ? 74  : (type == 18) ? 98  : 82;
        for (uint b = 0; b < nb; b++) {
            float4 w0, w1;
            decode8_vec(type, p + (ulong)b * bb, lane * 8, w0, w1);
            const uint xbase = b * QK_K + lane * 8;
            for (uint t = 0; t < T; t++) {
                device const float4 *x4 = (device const float4 *)(x + (ulong)t * n_in + xbase);
                acc[t] += dot(w0, x4[0]) + dot(w1, x4[1]);
            }
        }
    } else if (type == 0 || type == 1 || type == 30) {
        for (uint b = 0; b < n_in; b += 32) {
            const float v = elem_val(type, p, b + lane);
            for (uint t = 0; t < T; t++) acc[t] += v * x[t * n_in + b + lane];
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

// Batched dot_sigmoid for prefill: one 256-thread group per token t.
kernel void dot_sigmoid_batch(device const float *a   [[buffer(0)]],
                              device const float *b   [[buffer(1)]],
                              device float       *out [[buffer(2)]],
                              constant uint      &n   [[buffer(3)]],
                              uint t   [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float red[8];
    device const float *at = a + (ulong)t * n;
    float s = 0.0f;
    if (n % 4 == 0) {
        device const float4 *a4 = (device const float4 *)at;
        device const float4 *b4 = (device const float4 *)b;
        for (uint i = tid; i < n / 4; i += 256) s += dot(a4[i], b4[i]);
    } else {
        for (uint i = tid; i < n; i += 256) s += at[i] * b[i];
    }
    s = tg_sum256(s, red, tid);
    if (tid == 0) out[t] = 1.0f / (1.0f + exp(-s));
}

// Batched shared-expert tail for prefill: T tokens in one dispatch.
kernel void axpyg_hccomb_batch(device const float *moe    [[buffer(0)]],
                               device const float *sd     [[buffer(1)]],
                               device const float *gate   [[buffer(2)]],
                               device float       *res    [[buffer(3)]],
                               device const float *inject [[buffer(4)]],
                               constant uint      &n      [[buffer(5)]],
                               constant uint      &hc     [[buffer(6)]],
                               constant uint      &T      [[buffer(7)]],
                               uint gid [[thread_position_in_grid]]) {
    const uint t = gid / n, j = gid % n;
    if (t >= T) return;
    const float m = moe[(ulong)t * n + j] + sd[(ulong)t * n + j] * gate[t];
    device float *rt = res + (ulong)t * hc * n;
    device const float *inj = inject + (ulong)t * hc;
    for (uint s = 0; s < hc; s++) {
        rt[j + s * n] += m * 2.0f / (1.0f + exp(-inj[s] / float(hc)));
    }
}

// y[i] += a[i] + b[i]: fused PLE residual add.
kernel void add2_inplace(device float       *y [[buffer(0)]],
                         device const float *a [[buffer(1)]],
                         device const float *b [[buffer(2)]],
                         constant uint      &n [[buffer(3)]],
                         uint i [[thread_position_in_grid]]) {
    if (i < n) y[i] += a[i] + b[i];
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

// ---- Tiled quantized GEMM for prefill (64x32 output tile, 128 threads) ----
// Arguments travel in one struct because this driver drops setBytes past slot 7.
typedef struct {
    uint  type;
    uint  n_in;
    uint  n_out;
    uint  T;
    ulong row_bytes;
} gemm_args;

static inline void gemm_load8(uint type, device const uchar *p, uint k,
                              thread float4 &w0, thread float4 &w1) {
    if (type == 17 || type == 18 || type == 22 || type == 12 || type == 13 || type == 14) {
        const uint bb = (type == 12) ? 144 : (type == 13) ? 176 : (type == 14) ? 210
                      : (type == 17) ? 74  : (type == 18) ? 98  : 82;
        decode8_vec(type, p + (ulong)(k >> 8) * bb, k & 255u, w0, w1);
    } else if (type == 8) {
        device const uchar *q = p + (ulong)(k >> 5) * 34;
        const uint sub = (k & 31u) >> 3;
        device const ushort *qs = (device const ushort *)(q + 2 + sub * 8);
        const float d = half_at(q);
        w0 = d * float4(as_type<char4>(w32_at(qs)));
        w1 = d * float4(as_type<char4>(w32_at(qs + 2)));
    } else if (type == 20) {
        device const uchar *q = p + (ulong)(k >> 5) * 18;
        const uint sub = (k & 31u) >> 3;
        const uint shift = (sub >> 1) * 4;
        device const uchar *qs = q + 2 + (sub & 1) * 8;
        const float d = half_at(q);
        w0 = d * float4(kvalues_iq4nl[(qs[0] >> shift) & 0xF],
                        kvalues_iq4nl[(qs[1] >> shift) & 0xF],
                        kvalues_iq4nl[(qs[2] >> shift) & 0xF],
                        kvalues_iq4nl[(qs[3] >> shift) & 0xF]);
        w1 = d * float4(kvalues_iq4nl[(qs[4] >> shift) & 0xF],
                        kvalues_iq4nl[(qs[5] >> shift) & 0xF],
                        kvalues_iq4nl[(qs[6] >> shift) & 0xF],
                        kvalues_iq4nl[(qs[7] >> shift) & 0xF]);
    } else if (type == 1) {
        device const packed_half4 *h4 = (device const packed_half4 *)(p + (ulong)k * 2);
        w0 = float4(half4(h4[0]));
        w1 = float4(half4(h4[1]));
    } else if (type == 30) {
        device const ushort *bf = (device const ushort *)(p + (ulong)k * 2);
        const uint b0 = w32_at(bf), b1 = w32_at(bf + 2), b2 = w32_at(bf + 4), b3 = w32_at(bf + 6);
        w0 = float4(as_type<float>(b0 << 16), as_type<float>(b0 & 0xFFFF0000u),
                    as_type<float>(b1 << 16), as_type<float>(b1 & 0xFFFF0000u));
        w1 = float4(as_type<float>(b2 << 16), as_type<float>(b2 & 0xFFFF0000u),
                    as_type<float>(b3 << 16), as_type<float>(b3 & 0xFFFF0000u));
    } else if (type == 0) {
        device const packed_float4 *f4 = (device const packed_float4 *)(p + (ulong)k * 4);
        w0 = float4(f4[0]);
        w1 = float4(f4[1]);
    } else {
        w0 = float4(0.0f);
        w1 = float4(0.0f);
    }
}

// y[T][n_out] = x[T][n_in] * w[n_out][n_in]^T
// Grid: ((n_out + 63)/64, (T + 31)/32, 1), TG: (128, 1, 1).
// Requires n_in % 32 == 0 (and n_in % 256 == 0 for K/IQ quants).
kernel void gemm_quant(device const uchar *w    [[buffer(0)]],
                       device const float *x    [[buffer(1)]],
                       device float       *y    [[buffer(2)]],
                       constant gemm_args &args [[buffer(3)]],
                       uint2 tgpig [[threadgroup_position_in_grid]],
                       uint  tid   [[thread_index_in_threadgroup]]) {
    constexpr uint NR0 = 64, NR1 = 32, NK = 32;
    threadgroup float sa[NK * NR0]; // [k][r]
    threadgroup float sb[NK * NR1]; // [k][c]

    const uint r0 = tgpig.x * NR0;
    const uint c0 = tgpig.y * NR1;
    const uint n_in = args.n_in, n_out = args.n_out, T = args.T;
    const uint nr0 = (n_out - r0 < NR0) ? (n_out - r0) : NR0;
    const uint nr1 = (T - c0 < NR1) ? (T - c0) : NR1;

    // Coalesced 4-lane reads per weight row (matches Phase 2 fast layout).
    const uint load_r = tid >> 2;        // 0..31
    const uint load_k = (tid & 3u) * 8u; // 0, 8, 16, 24
    const uint lr0 = (load_r < nr0) ? load_r : 0u;
    const uint lr1 = ((load_r + 32u) < nr0) ? (load_r + 32u) : 0u;
    const uint lc  = (load_r < nr1) ? load_r : 0u;

    device const uchar *p0 = w + (ulong)(r0 + lr0) * args.row_bytes;
    device const uchar *p1 = w + (ulong)(r0 + lr1) * args.row_bytes;
    device const float *px = x + (ulong)(c0 + lc) * n_in;

    // 16 x 8 threads -> each thread computes a 4x4 output micro-tile.
    const uint tx = tid & 15u;       // 0..15 -> rows row0..row0+3
    const uint ty = tid >> 4;        // 0..7  -> cols col0..col0+3
    const uint row0 = tx * 4u;
    const uint col0 = ty * 4u;
    float4 acc0 = float4(0.0f), acc1 = float4(0.0f), acc2 = float4(0.0f), acc3 = float4(0.0f);

    for (uint k0 = 0; k0 < n_in; k0 += NK) {
        const uint k = k0 + load_k;
        float4 w0, w1;
        gemm_load8(args.type, p0, k, w0, w1);
        sa[(load_k + 0) * NR0 + load_r] = w0.x;
        sa[(load_k + 1) * NR0 + load_r] = w0.y;
        sa[(load_k + 2) * NR0 + load_r] = w0.z;
        sa[(load_k + 3) * NR0 + load_r] = w0.w;
        sa[(load_k + 4) * NR0 + load_r] = w1.x;
        sa[(load_k + 5) * NR0 + load_r] = w1.y;
        sa[(load_k + 6) * NR0 + load_r] = w1.z;
        sa[(load_k + 7) * NR0 + load_r] = w1.w;

        gemm_load8(args.type, p1, k, w0, w1);
        sa[(load_k + 0) * NR0 + load_r + 32u] = w0.x;
        sa[(load_k + 1) * NR0 + load_r + 32u] = w0.y;
        sa[(load_k + 2) * NR0 + load_r + 32u] = w0.z;
        sa[(load_k + 3) * NR0 + load_r + 32u] = w0.w;
        sa[(load_k + 4) * NR0 + load_r + 32u] = w1.x;
        sa[(load_k + 5) * NR0 + load_r + 32u] = w1.y;
        sa[(load_k + 6) * NR0 + load_r + 32u] = w1.z;
        sa[(load_k + 7) * NR0 + load_r + 32u] = w1.w;

        device const float4 *x4 = (device const float4 *)(px + k);
        const float4 xv0 = (load_r < nr1) ? x4[0] : float4(0.0f);
        const float4 xv1 = (load_r < nr1) ? x4[1] : float4(0.0f);
        sb[(load_k + 0) * NR1 + load_r] = xv0.x;
        sb[(load_k + 1) * NR1 + load_r] = xv0.y;
        sb[(load_k + 2) * NR1 + load_r] = xv0.z;
        sb[(load_k + 3) * NR1 + load_r] = xv0.w;
        sb[(load_k + 4) * NR1 + load_r] = xv1.x;
        sb[(load_k + 5) * NR1 + load_r] = xv1.y;
        sb[(load_k + 6) * NR1 + load_r] = xv1.z;
        sb[(load_k + 7) * NR1 + load_r] = xv1.w;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (col0 < nr1 && row0 < nr0) {
            for (uint kk = 0; kk < NK; kk++) {
                threadgroup const float4 *pa = (threadgroup const float4 *)(sa + kk * NR0 + row0);
                threadgroup const float4 *pb = (threadgroup const float4 *)(sb + kk * NR1 + col0);
                const float4 av = pa[0];
                const float4 bv = pb[0];
                acc0 = fma(av, float4(bv.x), acc0);
                acc1 = fma(av, float4(bv.y), acc1);
                acc2 = fma(av, float4(bv.z), acc2);
                acc3 = fma(av, float4(bv.w), acc3);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row0 >= nr0) return;
    const float4 outs[4] = { acc0, acc1, acc2, acc3 };
    for (uint j = 0; j < 4u; j++) {
        const uint c = c0 + col0 + j;
        if (c < T) {
            device float *dst = y + (ulong)c * n_out + (r0 + row0);
            if (row0 + 4u <= nr0) {
                dst[0] = outs[j].x;
                dst[1] = outs[j].y;
                dst[2] = outs[j].z;
                dst[3] = outs[j].w;
            } else {
                const float vals[4] = { outs[j].x, outs[j].y, outs[j].z, outs[j].w };
                for (uint i = 0; i < 4u; i++) {
                    if (row0 + i < nr0) dst[i] = vals[i];
                }
            }
        }
    }
}

// Chunk-local moe_accum: reads out from [0..ct)[n], writes into moe[token_idx[j0+t]][n].
kernel void moe_accum_c(device float       *moe       [[buffer(0)]],
                        device const float *out       [[buffer(1)]],
                        device const uint  *token_idx [[buffer(2)]],
                        device const float *weights   [[buffer(3)]],
                        constant uint      &n         [[buffer(4)]],
                        constant uint      &j0        [[buffer(5)]],
                        uint i [[thread_position_in_grid]]) {
    const uint t = i / n, c = i % n;
    const uint j = j0 + t;
    moe[(ulong)token_idx[j] * n + c] += weights[j] * out[(ulong)t * n + c];
}

// ---- Batched dense token-mixer and fused SSM prefill kernels ----
// Grid: (T * hc, 1, 1), TG: (256, 1, 1). Wraps w by (tg % hc).
kernel void grouped_rmsnorm_batch(device const float *x   [[buffer(0)]],
                                  device const float *w   [[buffer(1)]],
                                  device float       *y   [[buffer(2)]],
                                  constant uint      &n   [[buffer(3)]],
                                  constant uint      &hc  [[buffer(4)]],
                                  constant float     &eps [[buffer(5)]],
                                  uint tg  [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float red[8];
    const uint s = tg % hc;
    device const float *xr = x + (ulong)tg * n;
    device const float *wr = w + (ulong)s * n;
    device float *yr = y + (ulong)tg * n;
    float sum = 0.0f;
    if (n % 4 == 0) {
        device const float4 *x4 = (device const float4 *)xr;
        device const float4 *w4 = (device const float4 *)wr;
        device float4 *y4 = (device float4 *)yr;
        const uint n4 = n / 4;
        for (uint i = tid; i < n4; i += 256) { const float4 v = x4[i]; sum += dot(v, v); }
        sum = tg_sum256(sum, red, tid);
        const float scale = 1.0f / sqrt(sum / float(n) + eps);
        for (uint i = tid; i < n4; i += 256) y4[i] = x4[i] * scale * w4[i];
        return;
    }
    for (uint i = tid; i < n; i += 256) sum += xr[i] * xr[i];
    sum = tg_sum256(sum, red, tid);
    const float scale = 1.0f / sqrt(sum / float(n) + eps);
    for (uint i = tid; i < n; i += 256) yr[i] = xr[i] * scale * wr[i];
}

// Splits fused hc_*_di output [T][lr+hc] into lo[T][lr] (scaled by 1/hc + SiLU)
// and inject[T][hc]. Grid: ((T*(lr+hc)+255)/256, 1, 1), TG: (256, 1, 1).
kernel void hc_mix_prep_batch(device const float *di     [[buffer(0)]],
                              device float       *lo     [[buffer(1)]],
                              device float       *inject [[buffer(2)]],
                              constant uint      &lr     [[buffer(3)]],
                              constant uint      &hc     [[buffer(4)]],
                              constant uint      &T      [[buffer(5)]],
                              uint gid [[thread_position_in_grid]]) {
    const uint stride = lr + hc;
    const uint t = gid / stride;
    if (t >= T) return;
    const uint i = gid % stride;
    const float raw = di[gid];
    if (i < lr) {
        const float v = raw / float(hc);
        lo[(ulong)t * lr + i] = v / (1.0f + exp(-v));
    } else {
        inject[(ulong)t * hc + (i - lr)] = raw;
    }
}

// Grid: ((T*n+255)/256, 1, 1), TG: (256, 1, 1).
kernel void hc_mix_combine_batch(device const float *xn    [[buffer(0)]],
                                 device const float *gate  [[buffer(1)]],
                                 device float       *mixed [[buffer(2)]],
                                 constant uint      &n     [[buffer(3)]],
                                 constant uint      &hc    [[buffer(4)]],
                                 constant uint      &T     [[buffer(5)]],
                                 uint gid [[thread_position_in_grid]]) {
    const uint t = gid / n, j = gid % n;
    if (t >= T) return;
    const ulong base = (ulong)t * hc * n + j;
    float acc = 0.0f;
    for (uint s = 0; s < hc; s++) {
        const ulong i = base + (ulong)s * n;
        acc += xn[i] / (1.0f + exp(-gate[i]));
    }
    mixed[(ulong)t * n + j] = acc / float(hc);
}

// Grid: ((T*hc*n+255)/256, 1, 1), TG: (256, 1, 1).
kernel void hc_combine_batch(device float       *res       [[buffer(0)]],
                             device const float *block_out [[buffer(1)]],
                             device const float *inject    [[buffer(2)]],
                             constant uint      &n         [[buffer(3)]],
                             constant uint      &hc        [[buffer(4)]],
                             constant uint      &T         [[buffer(5)]],
                             uint gid [[thread_position_in_grid]]) {
    const uint hcn = hc * n;
    const uint t = gid / hcn;
    if (t >= T) return;
    const uint rem = gid % hcn;
    const uint s = rem / n, j = rem % n;
    const float w = 2.0f / (1.0f + exp(-inject[(ulong)t * hc + s] / float(hc)));
    res[gid] += block_out[(ulong)t * n + j] * w;
}

// Grid: (T, 1, 1), TG: (32, 1, 1).
kernel void router_topk_batch(device const float *logits   [[buffer(0)]],
                              device uint        *idx_out  [[buffer(1)]],
                              device float       *prob_out [[buffer(2)]],
                              constant uint      &n_expert [[buffer(3)]],
                              constant uint      &n_used   [[buffer(4)]],
                              uint tg   [[threadgroup_position_in_grid]],
                              uint lane [[thread_position_in_threadgroup]]) {
    const uint per = n_expert / 32;
    if (per > ROUTER_MAX_PER_LANE) return;
    device const float *lt = logits + (ulong)tg * n_expert;
    device uint *io = idx_out + (ulong)tg * n_used;
    device float *po = prob_out + (ulong)tg * n_used;

    float vals[ROUTER_MAX_PER_LANE];
    bool used[ROUTER_MAX_PER_LANE];
    for (uint i = 0; i < per; i++) {
        vals[i] = lt[lane + i * 32];
        used[i] = false;
    }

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
            io[r] = sel_idx[r];
            po[r] = exp(sel_val[r] - mx) / sum;
        }
    }
}

// Grid: ((T*n_v+255)/256, 1, 1), TG: (256, 1, 1).
kernel void ssm_gates_decay_batch(device const float *ba    [[buffer(0)]],
                                  device const float *dt    [[buffer(1)]],
                                  device const float *a     [[buffer(2)]],
                                  device float       *decay [[buffer(3)]],
                                  device float       *beta  [[buffer(4)]],
                                  constant uint      &n_v   [[buffer(5)]],
                                  constant uint      &T     [[buffer(6)]],
                                  uint gid [[thread_position_in_grid]]) {
    const uint t = gid / n_v, hh = gid % n_v;
    if (t >= T) return;
    device const float *bat = ba + (ulong)t * 2 * n_v;
    beta[(ulong)t * n_v + hh] = 1.0f / (1.0f + exp(-bat[hh]));
    const float x = bat[n_v + hh] + dt[hh];
    const float sp = x > 20.0f ? x : log(1.0f + exp(x));
    decay[(ulong)t * n_v + hh] = exp(a[hh] * sp);
}

typedef struct {
    uint n_ch;
    uint in_stride;
    uint T;
} conv_batch_args;

// Fused causal k=4, dil=1 depthwise conv1d + SiLU over T tokens.
// Loads weights and history once per channel. Grid: ((n_ch+255)/256, 1, 1).
kernel void conv1d_silu_batch(device const float       *qkvz [[buffer(0)]],
                              device const float       *w    [[buffer(1)]],
                              device float             *hist [[buffer(2)]],
                              device float             *y    [[buffer(3)]],
                              constant conv_batch_args &args [[buffer(4)]],
                              uint c [[thread_position_in_grid]]) {
    if (c >= args.n_ch) return;
    device const float *wc = w + (ulong)c * 4;
    device float *hc = hist + (ulong)c * 3;
    const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    float h0 = hc[0], h1 = hc[1], h2 = hc[2];
    const uint in_stride = args.in_stride, n_ch = args.n_ch, T = args.T;
    for (uint t = 0; t < T; t++) {
        const float x_t = qkvz[(ulong)t * in_stride + c];
        const float acc = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x_t;
        y[(ulong)t * n_ch + c] = acc / (1.0f + exp(-acc));
        h0 = h1;
        h1 = h2;
        h2 = x_t;
    }
    hc[0] = h0;
    hc[1] = h1;
    hc[2] = h2;
}

// Grid: (T * 2 * n_k, 1, 1), TG: (32, 1, 1).
kernel void l2norm_qk_batch(device float   *conv     [[buffer(0)]],
                            constant uint  &head     [[buffer(1)]],
                            constant uint  &n_k      [[buffer(2)]],
                            constant uint  &conv_dim [[buffer(3)]],
                            constant float &eps      [[buffer(4)]],
                            uint tg   [[threadgroup_position_in_grid]],
                            uint lane [[thread_position_in_threadgroup]]) {
    const uint qk = 2 * n_k;
    const uint t = tg / qk, h_idx = tg % qk;
    device float *xr = conv + (ulong)t * conv_dim + (ulong)h_idx * head;
    float sum = 0.0f;
    if (head % 4 == 0) {
        device float4 *x4 = (device float4 *)xr;
        for (uint i = lane; i < head / 4; i += 32) { const float4 v = x4[i]; sum += dot(v, v); }
        sum = simd_sum(sum);
        const float s = 1.0f / max(sqrt(sum), eps);
        for (uint i = lane; i < head / 4; i += 32) x4[i] *= s;
        return;
    }
    for (uint i = lane; i < head; i += 32) sum += xr[i] * xr[i];
    sum = simd_sum(sum);
    const float s = 1.0f / max(sqrt(sum), eps);
    for (uint i = lane; i < head; i += 32) xr[i] *= s;
}

typedef struct {
    uint  head;
    uint  n_k;
    uint  n_v;
    uint  key_dim;
    uint  conv_dim;
    uint  T;
    float scale;
} gdn_prefill_args;

// Fused T-step GDN recurrence: 1 simdgroup per (head, row j), BT=8 LDS staging
// for k/q/decay/beta, state row m[u] stays in registers across all T tokens.
// Matches ml_mix_ssm_encode operand mapping: q = conv + 0, k = conv + key_dim, v = conv + 2*key_dim.
// Grid: (n_v, (head + 7) / 8, 1), TG: (256, 1, 1) (8 simdgroups).
kernel void gdn_delta_prefill_sg(device float              *S     [[buffer(0)]],
                                 device const float        *conv  [[buffer(1)]],
                                 device const float        *decay [[buffer(2)]],
                                 device const float        *beta  [[buffer(3)]],
                                 device float              *out   [[buffer(4)]],
                                 constant gdn_prefill_args &args  [[buffer(5)]],
                                 uint2 tgpig [[threadgroup_position_in_grid]],
                                 uint  tid   [[thread_index_in_threadgroup]],
                                 uint  lane  [[thread_index_in_simdgroup]],
                                 uint  sg    [[simdgroup_index_in_threadgroup]]) {
    constexpr uint BT = 8;
    threadgroup float sk[BT * 256];
    threadgroup float sq[BT * 256];
    threadgroup float sdcy[BT];
    threadgroup float sbt[BT];

    const uint hh = tgpig.x;
    const uint j  = tgpig.y * 8u + sg;
    const uint head = args.head, n_k = args.n_k, n_v = args.n_v;
    const uint key_dim = args.key_dim, conv_dim = args.conv_dim, T = args.T;
    const uint v_dim = n_v * head;
    const uint n_t = head / 32;
    const uint kh = hh % n_k;
    const float scale = args.scale;
    const bool active = (j < head);
    const bool vec4_ok = (((head | key_dim | conv_dim) & 3u) == 0u);

    device float *Mr = S + ((ulong)hh * head + (active ? j : 0u)) * head;
    float m[GDN_SG_MAX_T];
    if (active) {
        for (uint u = 0; u < n_t; u++) m[u] = Mr[lane + 32 * u];
    }

    for (uint t0 = 0; t0 < T; t0 += BT) {
        const uint bt_n = (T - t0 < BT) ? (T - t0) : BT;
        if (vec4_ok) {
            const uint h4 = head >> 2;
            const uint tot4 = bt_n * h4;
            const uint q_off4 = (kh * head) >> 2;
            const uint k_off4 = (key_dim + kh * head) >> 2;
            threadgroup float4 *sq4 = (threadgroup float4 *)sq;
            threadgroup float4 *sk4 = (threadgroup float4 *)sk;
            for (uint idx = tid; idx < tot4; idx += 256u) {
                const uint dt = idx / h4;
                const uint e4 = idx % h4;
                device const float4 *ct4 = (device const float4 *)(conv + (ulong)(t0 + dt) * conv_dim);
                sq4[idx] = ct4[q_off4 + e4];
                sk4[idx] = ct4[k_off4 + e4];
            }
        } else {
            const uint tot = bt_n * head;
            for (uint idx = tid; idx < tot; idx += 256u) {
                const uint dt = idx / head;
                const uint e = idx % head;
                device const float *ct = conv + (ulong)(t0 + dt) * conv_dim;
                sq[idx] = ct[(ulong)kh * head + e];
                sk[idx] = ct[(ulong)key_dim + (ulong)kh * head + e];
            }
        }
        if (tid < bt_n) {
            sdcy[tid] = decay[(ulong)(t0 + tid) * n_v + hh];
            sbt[tid]  = beta[(ulong)(t0 + tid) * n_v + hh];
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            for (uint dt = 0; dt < bt_n; dt++) {
                const uint t = t0 + dt;
                const float dcy = sdcy[dt];
                const float bt  = sbt[dt];
                const float v_val = conv[(ulong)t * conv_dim + (ulong)2 * key_dim + (ulong)hh * head + j];
                threadgroup const float *qd = sq + dt * head;
                threadgroup const float *kd = sk + dt * head;
                float s = 0.0f;
                for (uint u = 0; u < n_t; u++) {
                    m[u] *= dcy;
                    s += m[u] * kd[lane + 32 * u];
                }
                s = simd_sum(s);
                const float dj = (v_val - s) * bt;
                float o = 0.0f;
                for (uint u = 0; u < n_t; u++) {
                    m[u] += dj * kd[lane + 32 * u];
                    o += m[u] * qd[lane + 32 * u];
                }
                o = simd_sum(o);
                if (lane == 0) out[(ulong)t * v_dim + (ulong)hh * head + j] = o * scale;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active) {
        for (uint u = 0; u < n_t; u++) Mr[lane + 32 * u] = m[u];
    }
}

// Narrow-M tiled quantized GEMM (32x32 output tile, 64 threads) for matrices
// with n_out <= 1024 to double threadgroup occupancy on the 24-CU 5600M.
// Grid: ((n_out + 31)/32, (T + 31)/32, 1), TG: (64, 1, 1).
kernel void gemm_quant_32(device const uchar *w    [[buffer(0)]],
                          device const float *x    [[buffer(1)]],
                          device float       *y    [[buffer(2)]],
                          constant gemm_args &args [[buffer(3)]],
                          uint2 tgpig [[threadgroup_position_in_grid]],
                          uint  tid   [[thread_index_in_threadgroup]]) {
    constexpr uint NR0 = 32, NR1 = 32, NK = 32;
    threadgroup float sa[NK * NR0]; // [k][r]
    threadgroup float sb[NK * NR1]; // [k][c]

    const uint r0 = tgpig.x * NR0;
    const uint c0 = tgpig.y * NR1;
    const uint n_in = args.n_in, n_out = args.n_out, T = args.T;
    const uint nr0 = (n_out - r0 < NR0) ? (n_out - r0) : NR0;
    const uint nr1 = (T - c0 < NR1) ? (T - c0) : NR1;

    const uint load_r = tid >> 2;        // 0..15 (coalesced 4-lane reads per row)
    const uint load_k = (tid & 3u) * 8u; // 0, 8, 16, 24
    const uint lr0 = (load_r < nr0) ? load_r : 0u;
    const uint lr1 = ((load_r + 16u) < nr0) ? (load_r + 16u) : 0u;
    const uint lc0 = (load_r < nr1) ? load_r : 0u;
    const uint lc1 = ((load_r + 16u) < nr1) ? (load_r + 16u) : 0u;

    device const uchar *p0 = w + (ulong)(r0 + lr0) * args.row_bytes;
    device const uchar *p1 = w + (ulong)(r0 + lr1) * args.row_bytes;
    device const float *px0 = x + (ulong)(c0 + lc0) * n_in;
    device const float *px1 = x + (ulong)(c0 + lc1) * n_in;

    // 8 x 8 threads -> each thread computes a 4x4 output micro-tile.
    const uint tx = tid & 7u;
    const uint ty = tid >> 3;
    const uint row0 = tx * 4u;
    const uint col0 = ty * 4u;
    float4 acc0 = float4(0.0f), acc1 = float4(0.0f), acc2 = float4(0.0f), acc3 = float4(0.0f);

    for (uint k0 = 0; k0 < n_in; k0 += NK) {
        const uint k = k0 + load_k;
        float4 w0, w1;
        gemm_load8(args.type, p0, k, w0, w1);
        sa[(load_k + 0) * NR0 + load_r] = w0.x;
        sa[(load_k + 1) * NR0 + load_r] = w0.y;
        sa[(load_k + 2) * NR0 + load_r] = w0.z;
        sa[(load_k + 3) * NR0 + load_r] = w0.w;
        sa[(load_k + 4) * NR0 + load_r] = w1.x;
        sa[(load_k + 5) * NR0 + load_r] = w1.y;
        sa[(load_k + 6) * NR0 + load_r] = w1.z;
        sa[(load_k + 7) * NR0 + load_r] = w1.w;

        gemm_load8(args.type, p1, k, w0, w1);
        sa[(load_k + 0) * NR0 + load_r + 16u] = w0.x;
        sa[(load_k + 1) * NR0 + load_r + 16u] = w0.y;
        sa[(load_k + 2) * NR0 + load_r + 16u] = w0.z;
        sa[(load_k + 3) * NR0 + load_r + 16u] = w0.w;
        sa[(load_k + 4) * NR0 + load_r + 16u] = w1.x;
        sa[(load_k + 5) * NR0 + load_r + 16u] = w1.y;
        sa[(load_k + 6) * NR0 + load_r + 16u] = w1.z;
        sa[(load_k + 7) * NR0 + load_r + 16u] = w1.w;

        device const float4 *x40 = (device const float4 *)(px0 + k);
        const float4 xv00 = (load_r < nr1) ? x40[0] : float4(0.0f);
        const float4 xv01 = (load_r < nr1) ? x40[1] : float4(0.0f);
        sb[(load_k + 0) * NR1 + load_r] = xv00.x;
        sb[(load_k + 1) * NR1 + load_r] = xv00.y;
        sb[(load_k + 2) * NR1 + load_r] = xv00.z;
        sb[(load_k + 3) * NR1 + load_r] = xv00.w;
        sb[(load_k + 4) * NR1 + load_r] = xv01.x;
        sb[(load_k + 5) * NR1 + load_r] = xv01.y;
        sb[(load_k + 6) * NR1 + load_r] = xv01.z;
        sb[(load_k + 7) * NR1 + load_r] = xv01.w;

        device const float4 *x41 = (device const float4 *)(px1 + k);
        const float4 xv10 = ((load_r + 16u) < nr1) ? x41[0] : float4(0.0f);
        const float4 xv11 = ((load_r + 16u) < nr1) ? x41[1] : float4(0.0f);
        sb[(load_k + 0) * NR1 + load_r + 16u] = xv10.x;
        sb[(load_k + 1) * NR1 + load_r + 16u] = xv10.y;
        sb[(load_k + 2) * NR1 + load_r + 16u] = xv10.z;
        sb[(load_k + 3) * NR1 + load_r + 16u] = xv10.w;
        sb[(load_k + 4) * NR1 + load_r + 16u] = xv11.x;
        sb[(load_k + 5) * NR1 + load_r + 16u] = xv11.y;
        sb[(load_k + 6) * NR1 + load_r + 16u] = xv11.z;
        sb[(load_k + 7) * NR1 + load_r + 16u] = xv11.w;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (col0 < nr1 && row0 < nr0) {
            for (uint kk = 0; kk < NK; kk++) {
                threadgroup const float4 *pa = (threadgroup const float4 *)(sa + kk * NR0 + row0);
                threadgroup const float4 *pb = (threadgroup const float4 *)(sb + kk * NR1 + col0);
                const float4 av = pa[0];
                const float4 bv = pb[0];
                acc0 = fma(av, float4(bv.x), acc0);
                acc1 = fma(av, float4(bv.y), acc1);
                acc2 = fma(av, float4(bv.z), acc2);
                acc3 = fma(av, float4(bv.w), acc3);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row0 >= nr0) return;
    const float4 outs[4] = { acc0, acc1, acc2, acc3 };
    for (uint j = 0; j < 4u; j++) {
        const uint c = c0 + col0 + j;
        if (c < T) {
            device float *dst = y + (ulong)c * n_out + (r0 + row0);
            if (row0 + 4u <= nr0) {
                dst[0] = outs[j].x;
                dst[1] = outs[j].y;
                dst[2] = outs[j].z;
                dst[3] = outs[j].w;
            } else {
                const float vals[4] = { outs[j].x, outs[j].y, outs[j].z, outs[j].w };
                for (uint i = 0; i < 4u; i++) {
                    if (row0 + i < nr0) dst[i] = vals[i];
                }
            }
        }
    }
}

// Batched PLE signed-sqrt gate. Grid: (T * hc, 1, 1), TG: (32, 1, 1).
kernel void ple_gate_batch(device const float *key   [[buffer(0)]],
                           device const float *qry   [[buffer(1)]],
                           device const float *val   [[buffer(2)]],
                           device float       *gated [[buffer(3)]],
                           constant uint      &n     [[buffer(4)]],
                           constant uint      &hc    [[buffer(5)]],
                           constant float     &inv   [[buffer(6)]],
                           uint tg   [[threadgroup_position_in_grid]],
                           uint lane [[thread_position_in_threadgroup]]) {
    const uint t = tg / hc;
    device const float *ks = key + (ulong)tg * n;
    device const float *qs = qry + (ulong)tg * n;
    device const float *vs = val + (ulong)t * n;
    device float *gs = gated + (ulong)tg * n;
    float d = 0.0f;
    for (uint i = lane; i < n; i += 32) d += ks[i] * qs[i];
    d = simd_sum(d) * inv;
    const float mag = sqrt(max(fabs(d), 1e-6f));
    const float sgn = d > 0.0f ? 1.0f : (d < 0.0f ? -1.0f : 0.0f);
    const float g = 1.0f / (1.0f + exp(-sgn * mag));
    for (uint i = lane; i < n; i += 32) gs[i] = vs[i] * g;
}

typedef struct {
    uint n_ch;
    uint k;
    uint dil;
    uint T;
} conv_dil_args;

// Fused causal dilated depthwise conv1d + SiLU over T tokens.
// Supports k <= 8 and hlen = (k - 1) * dil <= 32 (PLE uses k=4, dil=3 -> hlen=9).
kernel void conv1d_silu_dil_batch(device const float     *x    [[buffer(0)]],
                                  device const float     *w    [[buffer(1)]],
                                  device float           *hist [[buffer(2)]],
                                  device float           *y    [[buffer(3)]],
                                  constant conv_dil_args &args [[buffer(4)]],
                                  uint c [[thread_position_in_grid]]) {
    const uint n_ch = args.n_ch, k = args.k, dil = args.dil, T = args.T;
    if (c >= n_ch || k == 0 || k > 8) return;
    const uint hlen = (k - 1) * dil;
    if (hlen > 32) return;
    device const float *wc = w + (ulong)c * k;
    device float *hc = hist + (ulong)c * hlen;
    float wk[8];
    float hr[32];
    for (uint kk = 0; kk < k; kk++) wk[kk] = wc[kk];
    for (uint j = 0; j < hlen; j++) hr[j] = hc[j];
    for (uint t = 0; t < T; t++) {
        const float x_t = x[(ulong)t * n_ch + c];
        float acc = 0.0f;
        for (uint kk = 0; kk < k; kk++) {
            const uint back = (k - 1 - kk) * dil;
            acc += wk[kk] * (back == 0 ? x_t : hr[hlen - back]);
        }
        for (uint j = 0; j + 1 < hlen; j++) hr[j] = hr[j + 1];
        if (hlen > 0) hr[hlen - 1] = x_t;
        y[(ulong)t * n_ch + c] = acc / (1.0f + exp(-acc));
    }
    for (uint j = 0; j < hlen; j++) hc[j] = hr[j];
}

typedef struct {
    uint  head;
    uint  n_v;
    uint  conv_dim;
    uint  qkvz_stride;
    float eps;
} rmsms_batch_args;

// Grid: (T * n_v, 1, 1), TG: (32, 1, 1).
kernel void rmsnorm_mul_sigmoid_batch(device const float        *x    [[buffer(0)]],
                                      device const float        *w    [[buffer(1)]],
                                      device const float        *qkvz [[buffer(2)]],
                                      device float              *y    [[buffer(3)]],
                                      constant rmsms_batch_args &args [[buffer(4)]],
                                      uint tg   [[threadgroup_position_in_grid]],
                                      uint lane [[thread_position_in_threadgroup]]) {
    const uint head = args.head, n_v = args.n_v;
    const uint t = tg / n_v, hh = tg % n_v;
    device const float *xr = x + (ulong)tg * head;
    device const float *zr = qkvz + (ulong)t * args.qkvz_stride + args.conv_dim + (ulong)hh * head;
    device float *yr = y + (ulong)tg * head;
    float sum = 0.0f;
    if (head % 4 == 0) {
        device const float4 *x4 = (device const float4 *)xr;
        device const float4 *w4 = (device const float4 *)w;
        device const float4 *z4 = (device const float4 *)zr;
        device float4 *y4 = (device float4 *)yr;
        for (uint i = lane; i < head / 4; i += 32) { const float4 v = x4[i]; sum += dot(v, v); }
        sum = simd_sum(sum);
        const float scale = 1.0f / sqrt(sum / float(head) + args.eps);
        for (uint i = lane; i < head / 4; i += 32) {
            y4[i] = (x4[i] * scale * w4[i]) / (1.0f + exp(-z4[i]));
        }
        return;
    }
    for (uint i = lane; i < head; i += 32) sum += xr[i] * xr[i];
    sum = simd_sum(sum);
    const float scale = 1.0f / sqrt(sum / float(head) + args.eps);
    for (uint i = lane; i < head; i += 32) {
        yr[i] = (xr[i] * scale * w[i]) / (1.0f + exp(-zr[i]));
    }
}

// ---- Phase 3: wave-uniform 64x64 & 32x64 GEMMs (4x8 register micro-tile) ----
// Grid: ((n_out + 63)/64, (T + 63)/64, 1), TG: (128, 1, 1).
kernel void gemm_quant_64x64(device const uchar *w    [[buffer(0)]],
                             device const float *x    [[buffer(1)]],
                             device float       *y    [[buffer(2)]],
                             constant gemm_args &args [[buffer(3)]],
                             uint2 tgpig [[threadgroup_position_in_grid]],
                             uint  tid   [[thread_index_in_threadgroup]]) {
    constexpr uint NR0 = 64, NR1 = 64, NK = 32;
    threadgroup float sa[NK * NR0]; // [k][r] (8 KiB)
    threadgroup float sb[NK * NR1]; // [k][c] (8 KiB)

    const uint r0 = tgpig.x * NR0;
    const uint c0 = tgpig.y * NR1;
    const uint n_in = args.n_in, n_out = args.n_out, T = args.T;
    const uint nr0 = (n_out - r0 < NR0) ? (n_out - r0) : NR0;
    const uint nr1 = (T - c0 < NR1) ? (T - c0) : NR1;

    // 1 wave = 32 lanes along r/c, uniform k per wave -> 0 bank conflicts.
    const uint load_r = tid & 31u;       // 0..31
    const uint load_k = (tid >> 5) * 8u; // 0, 8, 16, 24
    const uint lr0 = (load_r < nr0) ? load_r : 0u;
    const uint lr1 = ((load_r + 32u) < nr0) ? (load_r + 32u) : 0u;
    const uint lc0 = (load_r < nr1) ? load_r : 0u;
    const uint lc1 = ((load_r + 32u) < nr1) ? (load_r + 32u) : 0u;

    device const uchar *p0 = w + (ulong)(r0 + lr0) * args.row_bytes;
    device const uchar *p1 = w + (ulong)(r0 + lr1) * args.row_bytes;
    device const float *px0 = x + (ulong)(c0 + lc0) * n_in;
    device const float *px1 = x + (ulong)(c0 + lc1) * n_in;

    // 16 x 8 threads -> each thread computes a 4x8 output micro-tile.
    const uint tx = tid & 15u;   // 0..15 -> rows row0..row0+3
    const uint ty = tid >> 4;    // 0..7  -> cols col0..col0+7
    const uint row0 = tx * 4u;
    const uint col0 = ty * 8u;
    float4 acc0 = float4(0.0f), acc1 = float4(0.0f), acc2 = float4(0.0f), acc3 = float4(0.0f);
    float4 acc4 = float4(0.0f), acc5 = float4(0.0f), acc6 = float4(0.0f), acc7 = float4(0.0f);

    for (uint k0 = 0; k0 < n_in; k0 += NK) {
        const uint k = k0 + load_k;
        float4 w0, w1;
        gemm_load8(args.type, p0, k, w0, w1);
        sa[(load_k + 0) * NR0 + load_r] = w0.x;
        sa[(load_k + 1) * NR0 + load_r] = w0.y;
        sa[(load_k + 2) * NR0 + load_r] = w0.z;
        sa[(load_k + 3) * NR0 + load_r] = w0.w;
        sa[(load_k + 4) * NR0 + load_r] = w1.x;
        sa[(load_k + 5) * NR0 + load_r] = w1.y;
        sa[(load_k + 6) * NR0 + load_r] = w1.z;
        sa[(load_k + 7) * NR0 + load_r] = w1.w;

        gemm_load8(args.type, p1, k, w0, w1);
        sa[(load_k + 0) * NR0 + load_r + 32u] = w0.x;
        sa[(load_k + 1) * NR0 + load_r + 32u] = w0.y;
        sa[(load_k + 2) * NR0 + load_r + 32u] = w0.z;
        sa[(load_k + 3) * NR0 + load_r + 32u] = w0.w;
        sa[(load_k + 4) * NR0 + load_r + 32u] = w1.x;
        sa[(load_k + 5) * NR0 + load_r + 32u] = w1.y;
        sa[(load_k + 6) * NR0 + load_r + 32u] = w1.z;
        sa[(load_k + 7) * NR0 + load_r + 32u] = w1.w;

        device const float4 *x40 = (device const float4 *)(px0 + k);
        const float4 xv00 = (load_r < nr1) ? x40[0] : float4(0.0f);
        const float4 xv01 = (load_r < nr1) ? x40[1] : float4(0.0f);
        sb[(load_k + 0) * NR1 + load_r] = xv00.x;
        sb[(load_k + 1) * NR1 + load_r] = xv00.y;
        sb[(load_k + 2) * NR1 + load_r] = xv00.z;
        sb[(load_k + 3) * NR1 + load_r] = xv00.w;
        sb[(load_k + 4) * NR1 + load_r] = xv01.x;
        sb[(load_k + 5) * NR1 + load_r] = xv01.y;
        sb[(load_k + 6) * NR1 + load_r] = xv01.z;
        sb[(load_k + 7) * NR1 + load_r] = xv01.w;

        device const float4 *x41 = (device const float4 *)(px1 + k);
        const float4 xv10 = ((load_r + 32u) < nr1) ? x41[0] : float4(0.0f);
        const float4 xv11 = ((load_r + 32u) < nr1) ? x41[1] : float4(0.0f);
        sb[(load_k + 0) * NR1 + load_r + 32u] = xv10.x;
        sb[(load_k + 1) * NR1 + load_r + 32u] = xv10.y;
        sb[(load_k + 2) * NR1 + load_r + 32u] = xv10.z;
        sb[(load_k + 3) * NR1 + load_r + 32u] = xv10.w;
        sb[(load_k + 4) * NR1 + load_r + 32u] = xv11.x;
        sb[(load_k + 5) * NR1 + load_r + 32u] = xv11.y;
        sb[(load_k + 6) * NR1 + load_r + 32u] = xv11.z;
        sb[(load_k + 7) * NR1 + load_r + 32u] = xv11.w;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (col0 < nr1 && row0 < nr0) {
            for (uint kk = 0; kk < NK; kk++) {
                const float4 av  = *(threadgroup const float4 *)(sa + kk * NR0 + row0);
                const float4 bv0 = *(threadgroup const float4 *)(sb + kk * NR1 + col0);
                const float4 bv1 = *(threadgroup const float4 *)(sb + kk * NR1 + col0 + 4u);
                acc0 = fma(av, float4(bv0.x), acc0);
                acc1 = fma(av, float4(bv0.y), acc1);
                acc2 = fma(av, float4(bv0.z), acc2);
                acc3 = fma(av, float4(bv0.w), acc3);
                acc4 = fma(av, float4(bv1.x), acc4);
                acc5 = fma(av, float4(bv1.y), acc5);
                acc6 = fma(av, float4(bv1.z), acc6);
                acc7 = fma(av, float4(bv1.w), acc7);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row0 >= nr0) return;
    const float4 outs[8] = { acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 };
    for (uint j = 0; j < 8u; j++) {
        const uint c = c0 + col0 + j;
        if (c < T) {
            device float *dst = y + (ulong)c * n_out + (r0 + row0);
            if (row0 + 4u <= nr0) {
                dst[0] = outs[j].x;
                dst[1] = outs[j].y;
                dst[2] = outs[j].z;
                dst[3] = outs[j].w;
            } else {
                const float vals[4] = { outs[j].x, outs[j].y, outs[j].z, outs[j].w };
                for (uint i = 0; i < 4u; i++) {
                    if (row0 + i < nr0) dst[i] = vals[i];
                }
            }
        }
    }
}

// Grid: ((n_out + 31)/32, (T + 63)/64, 1), TG: (64, 1, 1).
kernel void gemm_quant_32x64(device const uchar *w    [[buffer(0)]],
                             device const float *x    [[buffer(1)]],
                             device float       *y    [[buffer(2)]],
                             constant gemm_args &args [[buffer(3)]],
                             uint2 tgpig [[threadgroup_position_in_grid]],
                             uint  tid   [[thread_index_in_threadgroup]]) {
    constexpr uint NR0 = 32, NR1 = 64, NK = 32;
    threadgroup float sa[NK * NR0]; // [k][r] (4 KiB)
    threadgroup float sb[NK * NR1]; // [k][c] (8 KiB)

    const uint r0 = tgpig.x * NR0;
    const uint c0 = tgpig.y * NR1;
    const uint n_in = args.n_in, n_out = args.n_out, T = args.T;
    const uint nr0 = (n_out - r0 < NR0) ? (n_out - r0) : NR0;
    const uint nr1 = (T - c0 < NR1) ? (T - c0) : NR1;

    const uint load_r = tid & 31u;         // 0..31 (0 bank conflicts)
    const uint lk_base = (tid >> 5) * 16u; // wave 0: k=0,8; wave 1: k=16,24
    const uint lr = (load_r < nr0) ? load_r : 0u;
    const uint lc0 = (load_r < nr1) ? load_r : 0u;
    const uint lc1 = ((load_r + 32u) < nr1) ? (load_r + 32u) : 0u;

    device const uchar *pa = w + (ulong)(r0 + lr) * args.row_bytes;
    device const float *px0 = x + (ulong)(c0 + lc0) * n_in;
    device const float *px1 = x + (ulong)(c0 + lc1) * n_in;

    // 8 x 8 threads -> each thread computes a 4x8 output micro-tile.
    const uint tx = tid & 7u;
    const uint ty = tid >> 3;
    const uint row0 = tx * 4u;
    const uint col0 = ty * 8u;
    float4 acc0 = float4(0.0f), acc1 = float4(0.0f), acc2 = float4(0.0f), acc3 = float4(0.0f);
    float4 acc4 = float4(0.0f), acc5 = float4(0.0f), acc6 = float4(0.0f), acc7 = float4(0.0f);

    for (uint k0 = 0; k0 < n_in; k0 += NK) {
        const uint ka = k0 + lk_base;
        const uint kb = ka + 8u;
        float4 w0, w1;
        gemm_load8(args.type, pa, ka, w0, w1);
        sa[(lk_base + 0) * NR0 + load_r] = w0.x;
        sa[(lk_base + 1) * NR0 + load_r] = w0.y;
        sa[(lk_base + 2) * NR0 + load_r] = w0.z;
        sa[(lk_base + 3) * NR0 + load_r] = w0.w;
        sa[(lk_base + 4) * NR0 + load_r] = w1.x;
        sa[(lk_base + 5) * NR0 + load_r] = w1.y;
        sa[(lk_base + 6) * NR0 + load_r] = w1.z;
        sa[(lk_base + 7) * NR0 + load_r] = w1.w;

        gemm_load8(args.type, pa, kb, w0, w1);
        sa[(lk_base + 8)  * NR0 + load_r] = w0.x;
        sa[(lk_base + 9)  * NR0 + load_r] = w0.y;
        sa[(lk_base + 10) * NR0 + load_r] = w0.z;
        sa[(lk_base + 11) * NR0 + load_r] = w0.w;
        sa[(lk_base + 12) * NR0 + load_r] = w1.x;
        sa[(lk_base + 13) * NR0 + load_r] = w1.y;
        sa[(lk_base + 14) * NR0 + load_r] = w1.z;
        sa[(lk_base + 15) * NR0 + load_r] = w1.w;

        device const float4 *x40a = (device const float4 *)(px0 + ka);
        const float4 v0a0 = (load_r < nr1) ? x40a[0] : float4(0.0f);
        const float4 v0a1 = (load_r < nr1) ? x40a[1] : float4(0.0f);
        sb[(lk_base + 0) * NR1 + load_r] = v0a0.x;
        sb[(lk_base + 1) * NR1 + load_r] = v0a0.y;
        sb[(lk_base + 2) * NR1 + load_r] = v0a0.z;
        sb[(lk_base + 3) * NR1 + load_r] = v0a0.w;
        sb[(lk_base + 4) * NR1 + load_r] = v0a1.x;
        sb[(lk_base + 5) * NR1 + load_r] = v0a1.y;
        sb[(lk_base + 6) * NR1 + load_r] = v0a1.z;
        sb[(lk_base + 7) * NR1 + load_r] = v0a1.w;

        device const float4 *x40b = (device const float4 *)(px0 + kb);
        const float4 v0b0 = (load_r < nr1) ? x40b[0] : float4(0.0f);
        const float4 v0b1 = (load_r < nr1) ? x40b[1] : float4(0.0f);
        sb[(lk_base + 8)  * NR1 + load_r] = v0b0.x;
        sb[(lk_base + 9)  * NR1 + load_r] = v0b0.y;
        sb[(lk_base + 10) * NR1 + load_r] = v0b0.z;
        sb[(lk_base + 11) * NR1 + load_r] = v0b0.w;
        sb[(lk_base + 12) * NR1 + load_r] = v0b1.x;
        sb[(lk_base + 13) * NR1 + load_r] = v0b1.y;
        sb[(lk_base + 14) * NR1 + load_r] = v0b1.z;
        sb[(lk_base + 15) * NR1 + load_r] = v0b1.w;

        device const float4 *x41a = (device const float4 *)(px1 + ka);
        const float4 v1a0 = ((load_r + 32u) < nr1) ? x41a[0] : float4(0.0f);
        const float4 v1a1 = ((load_r + 32u) < nr1) ? x41a[1] : float4(0.0f);
        sb[(lk_base + 0) * NR1 + load_r + 32u] = v1a0.x;
        sb[(lk_base + 1) * NR1 + load_r + 32u] = v1a0.y;
        sb[(lk_base + 2) * NR1 + load_r + 32u] = v1a0.z;
        sb[(lk_base + 3) * NR1 + load_r + 32u] = v1a0.w;
        sb[(lk_base + 4) * NR1 + load_r + 32u] = v1a1.x;
        sb[(lk_base + 5) * NR1 + load_r + 32u] = v1a1.y;
        sb[(lk_base + 6) * NR1 + load_r + 32u] = v1a1.z;
        sb[(lk_base + 7) * NR1 + load_r + 32u] = v1a1.w;

        device const float4 *x41b = (device const float4 *)(px1 + kb);
        const float4 v1b0 = ((load_r + 32u) < nr1) ? x41b[0] : float4(0.0f);
        const float4 v1b1 = ((load_r + 32u) < nr1) ? x41b[1] : float4(0.0f);
        sb[(lk_base + 8)  * NR1 + load_r + 32u] = v1b0.x;
        sb[(lk_base + 9)  * NR1 + load_r + 32u] = v1b0.y;
        sb[(lk_base + 10) * NR1 + load_r + 32u] = v1b0.z;
        sb[(lk_base + 11) * NR1 + load_r + 32u] = v1b0.w;
        sb[(lk_base + 12) * NR1 + load_r + 32u] = v1b1.x;
        sb[(lk_base + 13) * NR1 + load_r + 32u] = v1b1.y;
        sb[(lk_base + 14) * NR1 + load_r + 32u] = v1b1.z;
        sb[(lk_base + 15) * NR1 + load_r + 32u] = v1b1.w;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (col0 < nr1 && row0 < nr0) {
            for (uint kk = 0; kk < NK; kk++) {
                const float4 av  = *(threadgroup const float4 *)(sa + kk * NR0 + row0);
                const float4 bv0 = *(threadgroup const float4 *)(sb + kk * NR1 + col0);
                const float4 bv1 = *(threadgroup const float4 *)(sb + kk * NR1 + col0 + 4u);
                acc0 = fma(av, float4(bv0.x), acc0);
                acc1 = fma(av, float4(bv0.y), acc1);
                acc2 = fma(av, float4(bv0.z), acc2);
                acc3 = fma(av, float4(bv0.w), acc3);
                acc4 = fma(av, float4(bv1.x), acc4);
                acc5 = fma(av, float4(bv1.y), acc5);
                acc6 = fma(av, float4(bv1.z), acc6);
                acc7 = fma(av, float4(bv1.w), acc7);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row0 >= nr0) return;
    const float4 outs[8] = { acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 };
    for (uint j = 0; j < 8u; j++) {
        const uint c = c0 + col0 + j;
        if (c < T) {
            device float *dst = y + (ulong)c * n_out + (r0 + row0);
            if (row0 + 4u <= nr0) {
                dst[0] = outs[j].x;
                dst[1] = outs[j].y;
                dst[2] = outs[j].z;
                dst[3] = outs[j].w;
            } else {
                const float vals[4] = { outs[j].x, outs[j].y, outs[j].z, outs[j].w };
                for (uint i = 0; i < 4u; i++) {
                    if (row0 + i < nr0) dst[i] = vals[i];
                }
            }
        }
    }
}

typedef struct {
    uint  head_dim;
    uint  n_rot;
    uint  n_heads;
    uint  pos0;
    float freq_base;
} rope_batch_args;

// Grid: (Tc * n_heads, 1, 1), TG: (32, 1, 1).
kernel void rope_neox_batch(device float             *x    [[buffer(0)]],
                            constant rope_batch_args &args [[buffer(1)]],
                            uint tg   [[threadgroup_position_in_grid]],
                            uint lane [[thread_position_in_threadgroup]]) {
    const uint t = tg / args.n_heads;
    const uint pos = args.pos0 + t;
    const uint hrot = args.n_rot / 2;
    device float *xh = x + (ulong)tg * args.head_dim;
    for (uint p = lane; p < hrot; p += 32) {
        const float theta = (float)pos * pow(args.freq_base, -2.0f * (float)p / (float)args.n_rot);
        const float c = cos(theta), s = sin(theta);
        const float x0 = xh[p], x1 = xh[p + hrot];
        xh[p]        = x0 * c - x1 * s;
        xh[p + hrot] = x0 * s + x1 * c;
    }
}

typedef struct {
    uint pos0;
    uint kv_blocks;
    uint kv_type;
} kv_wq_batch_args;

// Grid: (Tc * kv_blocks, 1, 1), TG: (32, 1, 1).
kernel void kv_write_quant_batch(device const float        *src  [[buffer(0)]],
                                 device uchar              *dst  [[buffer(1)]],
                                 constant kv_wq_batch_args &args [[buffer(2)]],
                                 uint tg   [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    const uint t = tg / args.kv_blocks;
    const uint b = tg % args.kv_blocks;
    const uint pos = args.pos0 + t;
    const float x = src[(ulong)tg * 32ul + (ulong)lane];
    const ulong gblk = (ulong)pos * (ulong)args.kv_blocks + (ulong)b;
    const uint kv_type = args.kv_type;
    if (kv_type == 1u) {
        ((device float *)dst)[gblk * 32ul + (ulong)lane] = x;
        return;
    }
    if (kv_type == 2u) {
        ((device half *)dst)[gblk * 32ul + (ulong)lane] = half(x);
        return;
    }
    const float amax = simd_max(fabs(x));
    if (kv_type == 3u) {
        const float d = amax / 127.0f;
        const float id = amax > 0.0f ? (127.0f / amax) : 0.0f;
        device uchar *blk = dst + gblk * 34ul;
        if (lane == 0u) {
            const ushort dh = as_type<ushort>(half(d));
            blk[0] = uchar(dh & 0xFFu);
            blk[1] = uchar(dh >> 8);
        }
        const int q = clamp(int(rint(x * id)), -127, 127);
        blk[2u + lane] = uchar(char(q));
        return;
    }
    if (kv_type == 4u) {
        const float d = amax / 15.0f;
        const float id = amax > 0.0f ? (15.0f / amax) : 0.0f;
        const uint q = uint(clamp(int(rint(x * id)) + 16, 0, 31));
        const uint qh = simd_sum(((q >> 4) & 1u) << lane);
        const uint hi_n = simd_shuffle(q, lane ^ 16u) & 0x0Fu;
        device uchar *blk = dst + gblk * 22ul;
        if (lane == 0u) {
            const ushort dh = as_type<ushort>(half(d));
            blk[0] = uchar(dh & 0xFFu);
            blk[1] = uchar(dh >> 8);
            blk[2] = uchar(qh & 0xFFu);
            blk[3] = uchar((qh >> 8) & 0xFFu);
            blk[4] = uchar((qh >> 16) & 0xFFu);
            blk[5] = uchar((qh >> 24) & 0xFFu);
        }
        if (lane < 16u) {
            blk[6u + lane] = uchar((q & 0x0Fu) | (hi_n << 4));
        }
        return;
    }
    const float d = amax / 7.0f;
    const float id = amax > 0.0f ? (7.0f / amax) : 0.0f;
    const uint q = uint(clamp(int(rint(x * id)) + 8, 0, 15));
    const uint hi_n = simd_shuffle(q, lane ^ 16u) & 0x0Fu;
    device uchar *blk = dst + gblk * 18ul;
    if (lane == 0u) {
        const ushort dh = as_type<ushort>(half(d));
        blk[0] = uchar(dh & 0xFFu);
        blk[1] = uchar(dh >> 8);
    }
    if (lane < 16u) {
        blk[2u + lane] = uchar((q & 0x0Fu) | (hi_n << 4));
    }
}

// ---- Phase 4: RDNA1 2x-rate half4 LDS GEMMs + batched QSA push + causal attn ----
// Grid: ((n_out + 63)/64, (T + 31)/32, 1), TG: (128, 1, 1).
kernel void gemm_quant_h16(device const uchar *w    [[buffer(0)]],
                           device const float *x    [[buffer(1)]],
                           device float       *y    [[buffer(2)]],
                           constant gemm_args &args [[buffer(3)]],
                           uint2 tgpig [[threadgroup_position_in_grid]],
                           uint  tid   [[thread_index_in_threadgroup]]) {
    constexpr uint NR0 = 64, NR1 = 32, NK = 32;
    constexpr uint SA_STR = 68, SB_STR = 36; // +4 padding: 8B-aligned, lower bank conflicts
    threadgroup half sa[NK * SA_STR];
    threadgroup half sb[NK * SB_STR];

    const uint r0 = tgpig.x * NR0;
    const uint c0 = tgpig.y * NR1;
    const uint n_in = args.n_in, n_out = args.n_out, T = args.T;
    const uint nr0 = (n_out - r0 < NR0) ? (n_out - r0) : NR0;
    const uint nr1 = (T - c0 < NR1) ? (T - c0) : NR1;

    const uint load_r = tid >> 2;        // 0..31 (coalesced)
    const uint load_k = (tid & 3u) * 8u; // 0, 8, 16, 24
    const uint lr0 = (load_r < nr0) ? load_r : 0u;
    const uint lr1 = ((load_r + 32u) < nr0) ? (load_r + 32u) : 0u;
    const uint lc  = (load_r < nr1) ? load_r : 0u;

    device const uchar *p0 = w + (ulong)(r0 + lr0) * args.row_bytes;
    device const uchar *p1 = w + (ulong)(r0 + lr1) * args.row_bytes;
    device const float *px = x + (ulong)(c0 + lc) * n_in;

    const uint tx = tid & 15u;
    const uint ty = tid >> 4;
    const uint row0 = tx * 4u;
    const uint col0 = ty * 4u;
    float4 acc0 = float4(0.0f), acc1 = float4(0.0f), acc2 = float4(0.0f), acc3 = float4(0.0f);

    for (uint k0 = 0; k0 < n_in; k0 += NK) {
        const uint k = k0 + load_k;
        float4 w0, w1;
        gemm_load8(args.type, p0, k, w0, w1);
        sa[(load_k + 0) * SA_STR + load_r] = half(w0.x);
        sa[(load_k + 1) * SA_STR + load_r] = half(w0.y);
        sa[(load_k + 2) * SA_STR + load_r] = half(w0.z);
        sa[(load_k + 3) * SA_STR + load_r] = half(w0.w);
        sa[(load_k + 4) * SA_STR + load_r] = half(w1.x);
        sa[(load_k + 5) * SA_STR + load_r] = half(w1.y);
        sa[(load_k + 6) * SA_STR + load_r] = half(w1.z);
        sa[(load_k + 7) * SA_STR + load_r] = half(w1.w);

        gemm_load8(args.type, p1, k, w0, w1);
        sa[(load_k + 0) * SA_STR + load_r + 32u] = half(w0.x);
        sa[(load_k + 1) * SA_STR + load_r + 32u] = half(w0.y);
        sa[(load_k + 2) * SA_STR + load_r + 32u] = half(w0.z);
        sa[(load_k + 3) * SA_STR + load_r + 32u] = half(w0.w);
        sa[(load_k + 4) * SA_STR + load_r + 32u] = half(w1.x);
        sa[(load_k + 5) * SA_STR + load_r + 32u] = half(w1.y);
        sa[(load_k + 6) * SA_STR + load_r + 32u] = half(w1.z);
        sa[(load_k + 7) * SA_STR + load_r + 32u] = half(w1.w);

        device const float4 *x4 = (device const float4 *)(px + k);
        const float4 xv0 = (load_r < nr1) ? x4[0] : float4(0.0f);
        const float4 xv1 = (load_r < nr1) ? x4[1] : float4(0.0f);
        sb[(load_k + 0) * SB_STR + load_r] = half(xv0.x);
        sb[(load_k + 1) * SB_STR + load_r] = half(xv0.y);
        sb[(load_k + 2) * SB_STR + load_r] = half(xv0.z);
        sb[(load_k + 3) * SB_STR + load_r] = half(xv0.w);
        sb[(load_k + 4) * SB_STR + load_r] = half(xv1.x);
        sb[(load_k + 5) * SB_STR + load_r] = half(xv1.y);
        sb[(load_k + 6) * SB_STR + load_r] = half(xv1.z);
        sb[(load_k + 7) * SB_STR + load_r] = half(xv1.w);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (col0 < nr1 && row0 < nr0) {
            half4 h0 = half4(0.0h), h1 = half4(0.0h), h2 = half4(0.0h), h3 = half4(0.0h);
            for (uint kk = 0; kk < NK; kk += 2u) {
                const half4 av0 = *(threadgroup const half4 *)(sa + kk * SA_STR + row0);
                const half4 bv0 = *(threadgroup const half4 *)(sb + kk * SB_STR + col0);
                h0 = fma(av0, half4(bv0.x), h0);
                h1 = fma(av0, half4(bv0.y), h1);
                h2 = fma(av0, half4(bv0.z), h2);
                h3 = fma(av0, half4(bv0.w), h3);

                const half4 av1 = *(threadgroup const half4 *)(sa + (kk + 1u) * SA_STR + row0);
                const half4 bv1 = *(threadgroup const half4 *)(sb + (kk + 1u) * SB_STR + col0);
                h0 = fma(av1, half4(bv1.x), h0);
                h1 = fma(av1, half4(bv1.y), h1);
                h2 = fma(av1, half4(bv1.z), h2);
                h3 = fma(av1, half4(bv1.w), h3);
            }
            acc0 += float4(h0);
            acc1 += float4(h1);
            acc2 += float4(h2);
            acc3 += float4(h3);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row0 >= nr0) return;
    const float4 outs[4] = { acc0, acc1, acc2, acc3 };
    for (uint j = 0; j < 4u; j++) {
        const uint c = c0 + col0 + j;
        if (c < T) {
            device float *dst = y + (ulong)c * n_out + (r0 + row0);
            if (row0 + 4u <= nr0) {
                dst[0] = outs[j].x;
                dst[1] = outs[j].y;
                dst[2] = outs[j].z;
                dst[3] = outs[j].w;
            } else {
                const float vals[4] = { outs[j].x, outs[j].y, outs[j].z, outs[j].w };
                for (uint i = 0; i < 4u; i++) {
                    if (row0 + i < nr0) dst[i] = vals[i];
                }
            }
        }
    }
}

// Grid: ((n_out + 31)/32, (T + 31)/32, 1), TG: (64, 1, 1).
kernel void gemm_quant_32_h16(device const uchar *w    [[buffer(0)]],
                              device const float *x    [[buffer(1)]],
                              device float       *y    [[buffer(2)]],
                              constant gemm_args &args [[buffer(3)]],
                              uint2 tgpig [[threadgroup_position_in_grid]],
                              uint  tid   [[thread_index_in_threadgroup]]) {
    constexpr uint NR0 = 32, NR1 = 32, NK = 32;
    constexpr uint SA_STR = 36, SB_STR = 36;
    threadgroup half sa[NK * SA_STR];
    threadgroup half sb[NK * SB_STR];

    const uint r0 = tgpig.x * NR0;
    const uint c0 = tgpig.y * NR1;
    const uint n_in = args.n_in, n_out = args.n_out, T = args.T;
    const uint nr0 = (n_out - r0 < NR0) ? (n_out - r0) : NR0;
    const uint nr1 = (T - c0 < NR1) ? (T - c0) : NR1;

    const uint load_r = tid >> 2;        // 0..15 (coalesced)
    const uint load_k = (tid & 3u) * 8u; // 0, 8, 16, 24
    const uint lr0 = (load_r < nr0) ? load_r : 0u;
    const uint lr1 = ((load_r + 16u) < nr0) ? (load_r + 16u) : 0u;
    const uint lc0 = (load_r < nr1) ? load_r : 0u;
    const uint lc1 = ((load_r + 16u) < nr1) ? (load_r + 16u) : 0u;

    device const uchar *p0 = w + (ulong)(r0 + lr0) * args.row_bytes;
    device const uchar *p1 = w + (ulong)(r0 + lr1) * args.row_bytes;
    device const float *px0 = x + (ulong)(c0 + lc0) * n_in;
    device const float *px1 = x + (ulong)(c0 + lc1) * n_in;

    const uint tx = tid & 7u;
    const uint ty = tid >> 3;
    const uint row0 = tx * 4u;
    const uint col0 = ty * 4u;
    float4 acc0 = float4(0.0f), acc1 = float4(0.0f), acc2 = float4(0.0f), acc3 = float4(0.0f);

    for (uint k0 = 0; k0 < n_in; k0 += NK) {
        const uint k = k0 + load_k;
        float4 w0, w1;
        gemm_load8(args.type, p0, k, w0, w1);
        sa[(load_k + 0) * SA_STR + load_r] = half(w0.x);
        sa[(load_k + 1) * SA_STR + load_r] = half(w0.y);
        sa[(load_k + 2) * SA_STR + load_r] = half(w0.z);
        sa[(load_k + 3) * SA_STR + load_r] = half(w0.w);
        sa[(load_k + 4) * SA_STR + load_r] = half(w1.x);
        sa[(load_k + 5) * SA_STR + load_r] = half(w1.y);
        sa[(load_k + 6) * SA_STR + load_r] = half(w1.z);
        sa[(load_k + 7) * SA_STR + load_r] = half(w1.w);

        gemm_load8(args.type, p1, k, w0, w1);
        sa[(load_k + 0) * SA_STR + load_r + 16u] = half(w0.x);
        sa[(load_k + 1) * SA_STR + load_r + 16u] = half(w0.y);
        sa[(load_k + 2) * SA_STR + load_r + 16u] = half(w0.z);
        sa[(load_k + 3) * SA_STR + load_r + 16u] = half(w0.w);
        sa[(load_k + 4) * SA_STR + load_r + 16u] = half(w1.x);
        sa[(load_k + 5) * SA_STR + load_r + 16u] = half(w1.y);
        sa[(load_k + 6) * SA_STR + load_r + 16u] = half(w1.z);
        sa[(load_k + 7) * SA_STR + load_r + 16u] = half(w1.w);

        device const float4 *x40 = (device const float4 *)(px0 + k);
        const float4 xv00 = (load_r < nr1) ? x40[0] : float4(0.0f);
        const float4 xv01 = (load_r < nr1) ? x40[1] : float4(0.0f);
        sb[(load_k + 0) * SB_STR + load_r] = half(xv00.x);
        sb[(load_k + 1) * SB_STR + load_r] = half(xv00.y);
        sb[(load_k + 2) * SB_STR + load_r] = half(xv00.z);
        sb[(load_k + 3) * SB_STR + load_r] = half(xv00.w);
        sb[(load_k + 4) * SB_STR + load_r] = half(xv01.x);
        sb[(load_k + 5) * SB_STR + load_r] = half(xv01.y);
        sb[(load_k + 6) * SB_STR + load_r] = half(xv01.z);
        sb[(load_k + 7) * SB_STR + load_r] = half(xv01.w);

        device const float4 *x41 = (device const float4 *)(px1 + k);
        const float4 xv10 = ((load_r + 16u) < nr1) ? x41[0] : float4(0.0f);
        const float4 xv11 = ((load_r + 16u) < nr1) ? x41[1] : float4(0.0f);
        sb[(load_k + 0) * SB_STR + load_r + 16u] = half(xv10.x);
        sb[(load_k + 1) * SB_STR + load_r + 16u] = half(xv10.y);
        sb[(load_k + 2) * SB_STR + load_r + 16u] = half(xv10.z);
        sb[(load_k + 3) * SB_STR + load_r + 16u] = half(xv10.w);
        sb[(load_k + 4) * SB_STR + load_r + 16u] = half(xv11.x);
        sb[(load_k + 5) * SB_STR + load_r + 16u] = half(xv11.y);
        sb[(load_k + 6) * SB_STR + load_r + 16u] = half(xv11.z);
        sb[(load_k + 7) * SB_STR + load_r + 16u] = half(xv11.w);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (col0 < nr1 && row0 < nr0) {
            half4 h0 = half4(0.0h), h1 = half4(0.0h), h2 = half4(0.0h), h3 = half4(0.0h);
            for (uint kk = 0; kk < NK; kk += 2u) {
                const half4 av0 = *(threadgroup const half4 *)(sa + kk * SA_STR + row0);
                const half4 bv0 = *(threadgroup const half4 *)(sb + kk * SB_STR + col0);
                h0 = fma(av0, half4(bv0.x), h0);
                h1 = fma(av0, half4(bv0.y), h1);
                h2 = fma(av0, half4(bv0.z), h2);
                h3 = fma(av0, half4(bv0.w), h3);

                const half4 av1 = *(threadgroup const half4 *)(sa + (kk + 1u) * SA_STR + row0);
                const half4 bv1 = *(threadgroup const half4 *)(sb + (kk + 1u) * SB_STR + col0);
                h0 = fma(av1, half4(bv1.x), h0);
                h1 = fma(av1, half4(bv1.y), h1);
                h2 = fma(av1, half4(bv1.z), h2);
                h3 = fma(av1, half4(bv1.w), h3);
            }
            acc0 += float4(h0);
            acc1 += float4(h1);
            acc2 += float4(h2);
            acc3 += float4(h3);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row0 >= nr0) return;
    const float4 outs[4] = { acc0, acc1, acc2, acc3 };
    for (uint j = 0; j < 4u; j++) {
        const uint c = c0 + col0 + j;
        if (c < T) {
            device float *dst = y + (ulong)c * n_out + (r0 + row0);
            if (row0 + 4u <= nr0) {
                dst[0] = outs[j].x;
                dst[1] = outs[j].y;
                dst[2] = outs[j].z;
                dst[3] = outs[j].w;
            } else {
                const float vals[4] = { outs[j].x, outs[j].y, outs[j].z, outs[j].w };
                for (uint i = 0; i < 4u; i++) {
                    if (row0 + i < nr0) dst[i] = vals[i];
                }
            }
        }
    }
}

typedef struct {
    uint  pos0;
    uint  Tc;
    uint  ratio;
    uint  idx_dim;
    uint  n_rot;
    uint  fill_kv;
    float freq_base;
    float eps;
} qsa_push_batch_args;

// Grid: (1, 1, 1), TG: (32, 1, 1). Replaces Tc serialized qsa_pool_push_f16 dispatches.
kernel void qsa_pool_push_batch(device const float           *idx_raw      [[buffer(0)]],
                                device const float           *ik_norm      [[buffer(1)]],
                                device float                 *idx_raw_ring [[buffer(2)]],
                                device half                  *idx_pool     [[buffer(3)]],
                                constant qsa_push_batch_args &args         [[buffer(4)]],
                                uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float acc[512];
    const uint ratio = args.ratio, idx_dim = args.idx_dim, n_rot = args.n_rot;
    if (ratio == 0u) return;
    const float inv_r = 1.0f / float(ratio);
    const uint half_r = n_rot >> 1;
    for (uint t = 0; t < args.Tc; t++) {
        const uint pos = args.pos0 + t;
        const bool commit_new = (pos % ratio == 0u && pos > 0u && pos > args.fill_kv);
        if (commit_new && pos >= ratio) {
            float ss = 0.0f;
            for (uint j = lane; j < idx_dim; j += 32u) {
                float sum = 0.0f;
                for (uint i = 0; i < ratio; i++) sum += idx_raw_ring[i * idx_dim + j];
                const float v = sum * inv_r;
                acc[j] = v;
                ss = fma(v, v, ss);
            }
            const float sc = rsqrt(simd_sum(ss) / float(idx_dim) + args.eps);
            for (uint j = lane; j < idx_dim; j += 32u) {
                acc[j] = acc[j] * sc * ik_norm[j];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const float rpos = float(pos - ratio);
            for (uint p = lane; p < half_r; p += 32u) {
                const float theta = rpos * pow(args.freq_base, -2.0f * float(p) / float(n_rot));
                const float c = cos(theta), s = sin(theta);
                const float x0 = acc[p], x1 = acc[p + half_r];
                acc[p]          = x0 * c - x1 * s;
                acc[p + half_r] = x0 * s + x1 * c;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            device half *dst = idx_pool + (ulong)(pos / ratio - 1u) * (ulong)idx_dim;
            for (uint j = lane; j < idx_dim; j += 32u) dst[j] = half(acc[j]);
        }
        device const float *rt = idx_raw + (ulong)t * (ulong)idx_dim;
        device float *slot = idx_raw_ring + (ulong)(pos % ratio) * (ulong)idx_dim;
        for (uint j = lane; j < idx_dim; j += 32u) slot[j] = rt[j];
    }
}

typedef struct {
    uint  pos0;
    uint  kv_dim;
    uint  nkv;
    uint  nh;
    uint  kv_type;
    float scale;
} attn_causal_args;

// Single-dispatch causal GQA prefill when all keys [0..pos] are selected (hd==256, gqa<=8).
// Grid: (nkv, Tc, 1), TG: (256, 1, 1).
kernel void attn_gqa_kv_causal_prefill(device const float        *q    [[buffer(0)]],
                                       device const uchar        *k    [[buffer(1)]],
                                       device const uchar        *v    [[buffer(2)]],
                                       device float              *out  [[buffer(3)]],
                                       constant attn_causal_args &args [[buffer(4)]],
                                       uint2 tgpig [[threadgroup_position_in_grid]],
                                       uint  warp  [[simdgroup_index_in_threadgroup]],
                                       uint  lane  [[thread_index_in_simdgroup]]) {
    threadgroup float k_sh[256];
    threadgroup float v_sh[256];
    const uint kvh = tgpig.x;
    const uint t   = tgpig.y;
    const uint pos = args.pos0 + t;
    const uint gqa = args.nh / args.nkv;
    const uint hh  = kvh * gqa + warp;
    const bool active_q = (warp < gqa);

    float qreg[8];
    if (active_q) {
        device const float *qh = q + ((ulong)t * (ulong)args.nh + (ulong)hh) * 256ul;
        for (uint b = 0; b < 8; b++) qreg[b] = qh[b * 32u + lane];
    }

    float m = -INFINITY;
    float l = 0.0f;
    float oreg[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

    const uint kv_blocks = args.kv_dim / 32u;
    const uint blk_idx = kvh * 8u + warp;

    for (uint pos_i = 0u; pos_i <= pos; pos_i++) {
        k_sh[warp * 32u + lane] = kv_load_lane(k, (ulong)pos_i, kv_blocks, blk_idx, lane, args.kv_type);
        v_sh[warp * 32u + lane] = kv_load_lane(v, (ulong)pos_i, kv_blocks, blk_idx, lane, args.kv_type);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active_q) {
            float acc = 0.0f;
            for (uint b = 0; b < 8; b++) acc = fma(qreg[b], k_sh[b * 32u + lane], acc);
            const float s = simd_sum(acc) * args.scale;
            if (pos_i == 0u) {
                m = s;
                l = 1.0f;
                for (uint b = 0; b < 8; b++) oreg[b] = v_sh[b * 32u + lane];
            } else {
                const float m_new = max(m, s);
                const float alpha = exp(m - m_new);
                const float p     = exp(s - m_new);
                l = fma(l, alpha, p);
                m = m_new;
                for (uint b = 0; b < 8; b++) {
                    oreg[b] = fma(p, v_sh[b * 32u + lane], oreg[b] * alpha);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active_q) {
        const float inv_l = l > 0.0f ? (1.0f / l) : 0.0f;
        device float *oh = out + ((ulong)t * (ulong)args.nh + (ulong)hh) * 256ul;
        for (uint b = 0; b < 8; b++) oh[b * 32u + lane] = oreg[b] * inv_l;
    }
}
