// Attention of a prompt tile with 8-bit scores, for both backends (dattn.m).
#include <metal_stdlib>
using namespace metal;
#define DA_UNROLL _Pragma("clang loop unroll(full)")
#define DA_LOOP _Pragma("clang loop unroll(disable)")   // unrolled, all its reads would come first and not fit in the registers
constant uint DA_KIND [[function_constant(0)]];
constant bool DA_Q8 = (DA_KIND & 1) != 0, DA_SINK = (DA_KIND & 2) != 0, DA_REL = (DA_KIND & 4) != 0, DA_BOTH = (DA_KIND & 8) != 0;   // SG_DA_* in dattn.h
#define DA_FAR 1024u   // distances in the table rel, no bias from there on
struct da_args { uint hd, nh, nkv, pos0, win; float scale; uint rows, T, ss; };   // sg_dattn_args
// half4 i of a row of the KV cache: fp16, or blocks of 32 int8 behind their scale, 36 bytes
static inline half4 da_kv4(device const half *c, ulong row, uint kvd, uint i) {
    if (!DA_Q8) return ((device const half4 *)(c + row * kvd))[i];
    device const uchar *b = (device const uchar *)c + (row * (kvd / 32) + i / 8) * 36;
    return half4(as_type<char4>(((device const uint *)(b + 4))[i % 8])) * *(device const half *)b;
}

// The layer's keys and the tile's queries are
// first copied to int8, a scale for 32 or 64 dims of a row, and the scores are the GPU's own dot products (see sengine.metal,
// "The 8-bit path"): 8 instructions for 32 dims, where fp32 sums take 32. Rows lie in panels, word after word, in
// the order of the threadgroup memory. A group is one query head and BT tokens, BK keys at a time; a thread owns 4 tokens x 8 keys.
// src/dotpatch.c counts the multiply-adds: 32 CW plain ones become dot products, all others subtract. So no exp() and no division.
struct da_q8_args { uint hd, nh, first, rows, n, b, panels, flat, cw; float scale; };   // rows first .. first + n of a ring (0: no ring), panels of b rows, a scale for cw words
template <bool KEYS, typename P>
static inline void da_q8_body(P x, device uint *z, device float *zs, constant da_q8_args &a, uint2 tg, uint tid, uint lane, uint sg, threadgroup uint (*tile)[33]) {
    // 8 rows per 256-thread group (1 warp per row), transposed via LDS so z writes are coalesced across rows
    const uint nw = a.hd / 4, idx0 = tg.x * 8, idx = idx0 + sg;
    const uint p = tg.y * a.panels + idx0 / a.b, at0 = idx0 % a.b, at = at0 + sg;
    const bool ok = idx < a.n;
    const uint r = a.first + idx, row = a.rows ? r % a.rows : r;
    const ulong o = ((ulong)row * a.nh + tg.y) * nw;
    const uint w_loc = tid >> 3, r_loc = tid & 7;
    const uint at_w = at0 + r_loc;
    const uint to_w = (at_w >> 2 & 1) * (a.b / 2) + (at_w >> 3) * 4 + (at_w & 3);
    const bool ok_w = (idx0 + r_loc) < a.n;
    DA_UNROLL for (uint i = 0; i < 4; i++) {
        if (i * 32 >= nw) break;
        const uint w = i * 32 + lane;
        const float4 v = (!ok || w >= nw) ? float4(0.0f) : KEYS ? float4(da_kv4((device const half *)x, row, a.nh * a.hd, tg.y * nw + w)) : float4(x[o + w]), u = fabs(v);
        float m = max(max(u.x, u.y), max(u.z, u.w));
        DA_UNROLL for (uint s = 1; s < 8; s *= 2) m = max(m, simd_shuffle_xor(m, s));
        if (a.cw > 8) m = max(m, simd_shuffle_xor(m, 8));
        const float d = as_type<float>(as_type<uint>(m / 127.0f) & ~3u), iv = m > 0.0f ? 1.0f / d : 0.0f;
        tile[sg][lane] = (ok && w < nw) ? as_type<uint>(char4(clamp(rint(v * iv), -127.0f, 127.0f))) : 0u;
        if (ok && w < nw && (w % a.cw) == 0) zs[((ulong)p * nw + w) / a.cw * a.b + at] = d * a.scale;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint ww = i * 32 + w_loc;
        if (ok_w && ww < nw) {
            z[((ulong)p * nw + ww) * a.b + (a.flat ? at_w : to_w)] = tile[r_loc][w_loc];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
kernel void da_keys(device const half4 *x [[buffer(0)]], device uint *z [[buffer(1)]], device float *zs [[buffer(2)]], constant da_q8_args &a [[buffer(3)]],
                   uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint tile[8][33];
    da_q8_body<true>(x, z, zs, a, tg, tid, lane, sg, tile);
}
kernel void da_queries(device const float4 *x [[buffer(0)]], device uint *z [[buffer(1)]], device float *zs [[buffer(2)]], constant da_q8_args &a [[buffer(3)]],
                   uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint tile[8][33];
    da_q8_body<false>(x, z, zs, a, tg, tid, lane, sg, tile);
}

#define DA_STEP(K) { \
    const float4 w0 = lw[K * (BK / 4) + kb], w1 = lw[K * (BK / 4) + KB + kb], x = lx[K * TB + tb]; \
    DA_UNROLL for (uint j = 0; j < 4; j++) DA_UNROLL for (uint i = 0; i < 8; i++) c[i][j] = fma(i < 4 ? w0[i & 3] : w1[i & 3], x[j], c[i][j]); }
template <uint H4, uint BT, uint BK, uint SV, uint KV, uint PW, uint CW>
static inline void da_body(device const float4 *zq, device const float4 *zk, device const half *v, device float *y, constant da_args &a,
                                device const float4 *sq, device const float4 *sk, constant uint4 &pn, device const float *sink, device const half *rel, uint2 tg, uint tid,
                                threadgroup float4 *lw, threadgroup float4 *lx, threadgroup half4 (*pw)[PW]) {
    constexpr uint KB = BK / 8, TB = BT / 4, NT = TB * KB, NV = H4 / SV, DV = SV / KB;
    threadgroup half4 *st = (threadgroup half4 *)lw;
    threadgroup float (*rd)[KB] = (threadgroup float (*)[KB])lx;
    const uint kvd = a.nkv * H4 * 4, h = tg.x, kh = h / (a.nh / a.nkv), t0 = tg.y * BT, tb = tid % TB, kb = tid / TB;
    const uint n32 = a.T == 0 ? 0 : 32, n16 = a.T == 0 ? 0 : 16, nh4 = a.T == 0 ? 0 : H4;
    const uint p0 = a.pos0 + t0, hi = a.pos0 + (DA_BOTH ? a.T : min(t0 + BT, a.T)), lo = a.win && p0 + 1 > a.win ? p0 + 1 - a.win : 0;
    const float base = as_type<float>(0x4b400000u | a.T >> 31);
    float4 acc[4][NV * DV];
    float4 m = -1e30f, l = 0.0f;
    DA_UNROLL for (uint j = 0; j < 4; j++) DA_UNROLL for (uint i = 0; i < NV * DV; i++) acc[j][i] = 0.0f;
    if (DA_SINK) DA_UNROLL for (uint j = 0; j < 4; j++) { m[j] = sink[min(t0 + tb * 4 + j, a.T - 1) * a.ss + h]; l[j] = kb == 0 ? 1.0f : 0.0f; }
    DA_LOOP for (uint pp = (lo - pn.x) / BK; pn.x + pp * BK < hi; pp++) {
        const uint k0 = pn.x + pp * BK, valid = min(BK, hi - k0), r0 = k0 % a.rows;
        device const float4 *wp = zk + (ulong)(kh * pn.z + pp) * H4 * (BK / 4), *xp = zq + (ulong)(h * pn.y + tg.y) * H4 * TB;
        device const float4 *wc = sk + (ulong)(kh * pn.z + pp) * (H4 / CW) * (BK / 4) + kb * 2, *xc = sq + (ulong)(h * pn.y + tg.y) * (H4 / CW) * TB + tb;
        float4 sc[8];
        DA_UNROLL for (uint i = 0; i < 8; i++) sc[i] = 0.0f;
        DA_LOOP for (uint e = 0; e < nh4; e += 16) {
            float4 vw[128 / BT], vx[128 / BK];
            DA_UNROLL for (uint i = 0; i < 128 / BT; i++) vw[i] = wp[e * (BK / 4) + i * NT + tid];
            DA_UNROLL for (uint i = 0; i < 128 / BK; i++) vx[i] = xp[e * TB + i * NT + tid];
            DA_UNROLL for (uint i = 0; i < 128 / BT; i++) lw[i * NT + tid] = vw[i];
            DA_UNROLL for (uint i = 0; i < 128 / BK; i++) lx[i * NT + tid] = vx[i];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            DA_LOOP for (uint k0 = 0; k0 < n16; k0 += CW) {
                float4 c[8];
                DA_UNROLL for (uint i = 0; i < 8; i++) c[i] = base;
                if (CW == 8) DA_UNROLL for (uint k = k0; k < k0 + CW; k++) DA_STEP(k)   // the driver unrolls the loop of 16 itself, later and with fewer registers
                else DA_LOOP for (uint k = k0; k < k0 + CW; k++) DA_STEP(k)
                const uint ch = (e + k0) / CW;
                const float4 cw[2] = { wc[ch * (BK / 4)], wc[ch * (BK / 4) + 1] }, cx = xc[ch * TB];
                DA_UNROLL for (uint i = 0; i < 8; i++) DA_UNROLL for (uint j = 0; j < 4; j++) { const float s = cw[i / 4][i & 3], p = fma(-c[i][j], s, s * base); sc[i][j] = fma(-p, cx[j], sc[i][j]); }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const uint4 pos = p0 + tb * 4 + uint4(0, 1, 2, 3), from = select(uint4(0), pos + 1 - a.win, a.win != 0 && pos + 1 > a.win);
        bool4 sees[8];
        float4 top = -1e30f;
        DA_UNROLL for (uint i = 0; i < 8; i++) {
            const uint at = k0 + kb * 8 + i;
            sees[i] = at < hi && (DA_BOTH || at <= pos) && at >= from;
            if (DA_REL) DA_UNROLL for (uint j = 0; j < 4; j++) if (sees[i][j] && pos[j] - at < DA_FAR) sc[i][j] += float(rel[((ulong)min(t0 + tb * 4 + j, a.T - 1) * a.nh + h) * DA_FAR + pos[j] - at]);
            sc[i] = select(float4(-1e30f), sc[i], sees[i]);
            top = max(top, sc[i]);
        }
        DA_UNROLL for (uint j = 0; j < 4; j++) rd[tb * 4 + j][kb] = top[j];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 mn = m;
        DA_UNROLL for (uint j = 0; j < 4; j++) DA_UNROLL for (uint b = 0; b < KB; b++) mn[j] = max(mn[j], rd[tb * 4 + j][b]);
        const float4 al = exp2((m - mn) * 1.44269504f);
        l *= al; m = mn;
        DA_UNROLL for (uint i = 0; i < 8; i++) { const float4 p = select(float4(0.0f), exp2((sc[i] - mn) * 1.44269504f), sees[i]); pw[kb * 8 + i][tb] = half4(p); l += p; }
        DA_UNROLL for (uint j = 0; j < 4; j++) DA_UNROLL for (uint i = 0; i < NV * DV; i++) acc[j][i] *= al[j];
        DA_LOOP for (uint c0 = 0; c0 < valid; c0 += KV) DA_UNROLL for (uint e = 0; e < NV; e++) {
            half4 zv[KV * SV / NT];
            DA_UNROLL for (uint i = 0; i < KV * SV / NT; i++) {
                const uint at = i * NT + tid, r = r0 + min(c0 + at / SV, valid - 1);
                zv[i] = da_kv4(v, r < a.rows ? r : r - a.rows, kvd, kh * H4 + e * SV + at % SV);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            DA_UNROLL for (uint i = 0; i < KV * SV / NT; i++) { const uint at = i * NT + tid; st[at / SV * (SV + 1) + at % SV] = zv[i]; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            DA_LOOP for (uint c1 = 0; c1 < KV; c1 += 32) {
                half4 s[4][DV];
                DA_UNROLL for (uint j = 0; j < 4; j++) DA_UNROLL for (uint i = 0; i < DV; i++) s[j][i] = 0.0h;
                DA_LOOP for (uint c = c1; c < c1 + n32; c += 4) {
                    half4 p[4], x[4][DV];
                    DA_UNROLL for (uint n = 0; n < 4; n++) { p[n] = pw[c0 + c + n][tb]; DA_UNROLL for (uint i = 0; i < DV; i++) x[n][i] = st[(c + n) * (SV + 1) + kb * DV + i]; }
                    DA_UNROLL for (uint n = 0; n < 4; n++) DA_UNROLL for (uint i = 0; i < DV; i++) DA_UNROLL for (uint j = 0; j < 4; j++) s[j][i] = fma(half4(p[n][j]), x[n][i], s[j][i]);
                }
                DA_UNROLL for (uint j = 0; j < 4; j++) DA_UNROLL for (uint i = 0; i < DV; i++) acc[j][e * DV + i] += float4(s[j][i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    DA_UNROLL for (uint j = 0; j < 4; j++) rd[tb * 4 + j][kb] = l[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    DA_UNROLL for (uint j = 0; j < 4; j++) {
        const uint t = t0 + tb * 4 + j;
        float n = 0.0f;
        DA_UNROLL for (uint b = 0; b < KB; b++) n += rd[tb * 4 + j][b];
        const float q = fast::rsqrt(n), nn = q * q;
        device float4 *o = (device float4 *)y + ((ulong)t * a.nh + h) * H4;
        if (t < a.T) DA_UNROLL for (uint e = 0; e < NV; e++) DA_UNROLL for (uint i = 0; i < DV; i++) o[e * SV + kb * DV + i] = acc[j][e * DV + i] * nn;
    }
}
#define DATTN(NAME, H4, BT, BK, SV, KV, PW, CW) \
kernel void NAME(device const float4 *zq [[buffer(0)]], device const float4 *zk [[buffer(1)]], device const half *v [[buffer(2)]], device float *y [[buffer(3)]], \
                 constant da_args &a [[buffer(4)]], device const float *sink [[buffer(5), function_constant(DA_SINK)]], device const half *rel [[buffer(6), function_constant(DA_REL)]], device const float4 *sq [[buffer(7)]], device const float4 *sk [[buffer(8)]], constant uint4 &pn [[buffer(9)]], \
                 uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup float4 lw[BK * 4 > KV * (SV + 1) / 2 + 1 ? BK * 4 : KV * (SV + 1) / 2 + 1], lx[BT * 4]; \
    threadgroup half4 pw[BK][PW]; \
    da_body<H4, BT, BK, SV, KV, PW, CW>(zq, zk, v, y, a, sq, sk, pn, DA_SINK ? sink : 0, DA_REL ? rel : 0, tg, tid, lw, lx, pw); \
}
// head size: whichever of 64 x 64 and 32 x 128 was faster (DESIGN.md)
DATTN(da_attn_64, 16, 64, 64, 16, 64, 17, 8)
DATTN(da_attn_128, 32, 64, 64, 32, 32, 17, 16)
DATTN(da_attn_256, 64, 32, 128, 32, 32, 9, 16)
DATTN(da_attn_512, 128, 32, 128, 32, 32, 9, 16)

// Qwen4's choice of key blocks: how well each token's 4 indexer queries fit each block's key, the sum of
// max(q . key, 0) over the 4, with 128 dims a row and the same int8 rows. A group is 16 tokens and 64 blocks,
// a thread 1 token and 8 blocks.
struct da_fit_args { uint pos0, ratio, stride, T; };
kernel void da_fit(device const float4 *zq [[buffer(0)]], device const float4 *zk [[buffer(1)]], device float *score [[buffer(2)]], constant da_fit_args &a [[buffer(3)]],
                   device const float4 *sq [[buffer(4)]], device const float4 *sk [[buffer(5)]],
                   uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint H4 = 32, BT = 64, BK = 64, KB = BK / 8, TB = BT / 4, NT = TB * KB, CW = 16;
    threadgroup float4 lw[BK * 4], lx[BT * 4];
    const uint tb = tid % TB, kb = tid / TB, t = tg.y * TB + tb, p0 = tg.x * BK, p = p0 + kb * 8;
    if (p0 >= (a.pos0 + min(a.T, tg.y * TB + TB) - 1) / a.ratio) return;
    const uint n32 = a.T == 0 ? 0 : 32, n16 = a.T == 0 ? 0 : 16;   // as in da_body: loops for the driver to unroll
    const float base = as_type<float>(0x4b400000u | a.T >> 31);
    device const float4 *wp = zk + (ulong)tg.x * H4 * (BK / 4), *xp = zq + (ulong)tg.y * H4 * TB;
    device const float4 *wc = sk + (ulong)tg.x * (H4 / CW) * (BK / 4) + kb * 2, *xc = sq + (ulong)tg.y * (H4 / CW) * TB + tb;
    float4 sc[8];
    DA_UNROLL for (uint i = 0; i < 8; i++) sc[i] = 0.0f;
    DA_LOOP for (uint e = 0; e < n32; e += 16) {
        float4 vw[2], vx[2];
        DA_UNROLL for (uint i = 0; i < 2; i++) { vw[i] = wp[e * (BK / 4) + i * NT + tid]; vx[i] = xp[e * TB + i * NT + tid]; }
        DA_UNROLL for (uint i = 0; i < 2; i++) { lw[i * NT + tid] = vw[i]; lx[i * NT + tid] = vx[i]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 c[8];
        DA_UNROLL for (uint i = 0; i < 8; i++) c[i] = base;
        DA_LOOP for (uint k = 0; k < n16; k++) DA_STEP(k)
        const float4 cw[2] = { wc[e / CW * (BK / 4)], wc[e / CW * (BK / 4) + 1] }, cx = xc[e / CW * TB];
        DA_UNROLL for (uint i = 0; i < 8; i++) DA_UNROLL for (uint j = 0; j < 4; j++) { const float s = cw[i / 4][i & 3], v = fma(-c[i][j], s, s * base); sc[i][j] = fma(-v, cx[j], sc[i][j]); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (t >= a.T) return;
    const uint n = (a.pos0 + t) / a.ratio;   // the token's finished blocks
    device float *o = score + (ulong)t * a.stride + p;
    DA_UNROLL for (uint i = 0; i < 8; i++) {
        const float4 s = max(sc[i], 0.0f);
        if (p + i < n) o[i] = (s.x + s.y) + (s.z + s.w) + 0.0f;   // + 0 turns a -0 into +0: the selection compares bit patterns
    }
}
