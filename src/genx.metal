// Kernels of the general graph backend (genx.m): one library, every weight
// format selected by a function constant, rows in the gx_format.h layout.
#include <metal_stdlib>
using namespace metal;
#include "quant_tables.h"

constant uint GXT   [[function_constant(0)]];   // weight type
constant uint GXR_c [[function_constant(1)]];   // matvec: rows per simdgroup
constant uint GXR = is_function_constant_defined(GXR_c) ? GXR_c : 8;

struct gx_mat { uint n_in, n_out, T, xs, ys, row_bytes, off_b, off_s, off_d, flags; };

// ---- weights ---------------------------------------------------------------
// A chunk is 32 consecutive weights of a row. weight = s * q - m, with one
// (s, m) per half chunk.
struct gx_raw { uint4 a, b; uint2 h; float s0, s1, m0, m1; };

constant bool GX_FP4 = GXT == 39 || GXT == 40;
constant bool GX_NIB = GX_FP4 || GXT == 2 || GXT == 6 || GXT == 12 || GXT == 13 || GXT == 14 || GXT == 20 || GXT == 23;
constant bool GX_MIN = GXT == 19 || GXT == 2 || GXT == 6 || GXT == 12 || GXT == 13 || GXT == 14 || GXT == 41 || GXT == 42 || GXT == 142;

static inline gx_raw gx_load(device const uchar *row, uint c, constant gx_mat &w) {
    gx_raw r;
    r.a = 0; r.b = 0; r.h = 0; r.s0 = r.s1 = 1.0f; r.m0 = r.m1 = 0.0f;
    device const uchar *S = row + w.off_s, *D = row + w.off_d;
    if (GX_NIB) r.a = ((device const uint4 *)row)[c];
    if (GXT == 2 || GXT == 20 || GXT == 6) {
        r.s0 = r.s1 = float(((device const half *)D)[c]);
        if (GXT == 2) r.m0 = r.m1 = 8.0f * r.s0;
        if (GXT == 6) { r.m0 = r.m1 = 16.0f * r.s0; r.h.x = ((device const uint *)(row + w.off_b))[c]; }
    } else if (GXT == 12 || GXT == 13) {
        if (GXT == 13) r.h.x = ((device const uint *)(row + w.off_b))[c];
        const float2 sm = float2(((device const uchar2 *)S)[c]) * float2(((device const half2 *)D)[c / 8]);
        r.s0 = r.s1 = sm.x; r.m0 = r.m1 = sm.y;
    } else if (GXT == 14) {
        r.h = ((device const uint2 *)(row + w.off_b))[c];
        const float2 s = float2(((device const char2 *)S)[c]) * float(((device const half *)D)[c / 8]);
        r.s0 = s.x; r.s1 = s.y; r.m0 = 32.0f * s.x; r.m1 = 32.0f * s.y;
    } else if (GXT == 8) {
        r.a = ((device const uint4 *)row)[2 * c]; r.b = ((device const uint4 *)row)[2 * c + 1];
        r.s0 = r.s1 = float(((device const half *)D)[c]);
    } else if (GXT == 23) {
        r.s0 = r.s1 = float(((device const char *)S)[c]) * float(((device const half *)D)[c / 8]);
    } else if (GXT == 19) {   // q is the digit 0..2: weight = s * (q - 1 +- 1/8)
        r.a.x = ((device const uint *)row)[c];
        const uint h = ((device const ushort *)S)[c];
        r.h.x = h;
        r.s0 = r.s1 = float(((device const half *)D)[c / 8]) * float(2 * ((h >> 12) & 7) + 1);
        r.m0 = r.m1 = r.s0 * (h & 0x8000 ? 1.125f : 0.875f);
    } else if (GXT == 39) {
        r.s0 = r.s1 = as_type<float>(uint(max(uint(S[c]), 2u) - 1) << 23);   // below: under the smallest normal number
    } else if (GXT == 40) {
        const uint2 e = uint2(((device const uchar2 *)S)[c]) & 127;
        const float2 d = select(as_type<float2>((e << 20) + (119u << 23)), float2(e) * 0x1p-10f, e < 8);
        r.s0 = d.x; r.s1 = d.y;
    } else if (GXT == 42 || GXT == 142) {
        r.h = ((device const uint2 *)row)[c];
        r.s0 = r.s1 = r.m0 = r.m1 = float(((device const half *)D)[c / (GXT == 42 ? 2 : 4)]);
    } else if (GXT == 41) {
        r.h.x = ((device const uint *)row)[c];
        r.m0 = r.m1 = float(((device const half *)D)[c / 4]);
        r.s0 = r.s1 = 2.0f * r.m0;
    } else if (GXT == 16) {
        r.a.x = ((device const uint *)row)[c];
        r.h.x = ((device const uint *)(row + w.off_b))[c];
        r.s0 = r.s1 = float(((device const half *)D)[c / 8]) * (0.5f + float(r.h.x >> 28)) * 0.25f;
    } else if (GXT == 18) {
        r.a.xy = ((device const uint2 *)row)[c];
        r.h.x = ((device const uint *)(row + w.off_b))[c];
        r.s0 = r.s1 = float(((device const half *)D)[c / 8]) * (0.5f + float(r.h.x >> 28)) * 0.5f;
    } else if (GXT == 17) {
        r.a.xy = ((device const uint2 *)row)[c];
        const uint sc = S[c];
        const float d = float(((device const half *)D)[c / 8]) * 0.25f;
        r.s0 = d * (0.5f + float(sc & 15)); r.s1 = d * (0.5f + float(sc >> 4));
    } else if (GXT == 22) {
        r.a.x = ((device const uint *)row)[c];
        r.h.x = ((device const uint *)(row + w.off_b))[c];
        const uint2 sc = uint2(((device const uchar2 *)S)[c]);
        r.a.y = sc.x;
        const float d = float(((device const half *)D)[c / 8]) * 0.25f;
        r.s0 = d * (0.5f + float(sc.y & 15)); r.s1 = d * (0.5f + float(sc.y >> 4));
    } else if (GXT == 0) {
        // F32 rows are read directly in gx_mvc_rows; avoid a dead global load here.
    }
    return r;
}

static inline float4 gx_u4(uint v) { return float4(as_type<uchar4>(v)); }
static inline float4 gx_nl(uint v) {
    const uchar4 i = as_type<uchar4>(v);
    if (GX_FP4) return float4(kvalues_mxfp4[i.x], kvalues_mxfp4[i.y], kvalues_mxfp4[i.z], kvalues_mxfp4[i.w]);
    return float4(kvalues_iq4nl[i.x], kvalues_iq4nl[i.y], kvalues_iq4nl[i.z], kvalues_iq4nl[i.w]);
}
// negate element j where bit j of s is set
static inline float4 gx_sgn(float4 v, uint s) {
    return as_type<float4>(as_type<uint4>(v) ^ ((uint4(s) << uint4(31, 30, 29, 28)) & 0x80000000u));
}
static inline void gx_grid8(ulong g, uint s, thread float4 &q0, thread float4 &q1) {
    q0 = gx_sgn(gx_u4(uint(g)), s);
    q1 = gx_sgn(gx_u4(uint(g >> 32)), s >> 4);
}
static inline uint gx_par7(uint s7) { return s7 | ((popcount(s7) & 1u) << 7); }

// IQ1_S: the 8 digits of group l, 2 bits each
static inline uint gx_digits(thread const gx_raw &r, uint l) { return iq1s_grid2[((r.a.x >> (8 * l)) & 255) | (((r.h.x >> (3 * l)) & 7) << 8)]; }
// q of weights 16*hf .. 16*hf+15 of a chunk
static inline void gx_q16(thread const gx_raw &r, uint hf, thread float4 *q) {
    if (GX_NIB) {
        const uint4 n = (hf ? r.a >> 4 : r.a) & 0x0F0F0F0Fu;
        if (GXT == 20 || GXT == 23 || GX_FP4) for (uint i = 0; i < 4; i++) q[i] = gx_nl(n[i]);
        else if (GXT == 13 || GXT == 6)
            for (uint i = 0; i < 4; i++) q[i] = gx_u4(n[i] | (((r.h.x >> (4 * hf + i)) & 0x01010101u) << 4));
        else if (GXT == 14)
            for (uint i = 0; i < 4; i++) q[i] = gx_u4(n[i] | ((((hf ? r.h.y : r.h.x) >> (2 * i)) & 0x03030303u) << 4));
        else for (uint i = 0; i < 4; i++) q[i] = gx_u4(n[i]);
    } else if (GXT == 8) {
        const uint4 n = hf ? r.b : r.a;
        for (uint i = 0; i < 4; i++) q[i] = float4(as_type<char4>(n[i]));
    } else if (GXT == 42 || GXT == 142) {
        const uint h = hf ? r.h.y : r.h.x;
        for (uint i = 0; i < 4; i++) q[i] = gx_u4((h >> (2 * i)) & 0x03030303u);
    } else if (GXT == 19) {
        for (uint i = 0; i < 2; i++) {
            const uint l = 2 * hf + i, g = gx_digits(r, l);
            q[2 * i] = float4((uint4(g) >> uint4(0, 2, 4, 6)) & 3); q[2 * i + 1] = float4((uint4(g) >> uint4(8, 10, 12, 14)) & 3);
        }
    } else if (GXT == 41) {
        for (uint i = 0; i < 4; i++) q[i] = gx_u4((r.h.x >> (4 * hf + i)) & 0x01010101u);
    } else if (GXT == 16) {
        for (uint i = 0; i < 2; i++) {
            const uint l = 2 * hf + i;
            gx_grid8(iq2xxs_grid[(r.a.x >> (8 * l)) & 255], gx_par7((r.h.x >> (7 * l)) & 127), q[2 * i], q[2 * i + 1]);
        }
    } else if (GXT == 18) {
        const uint g = hf ? r.a.y : r.a.x;
        for (uint i = 0; i < 2; i++) {
            const uint s = gx_par7((r.h.x >> (7 * (2 * hf + i))) & 127);
            q[2 * i]     = gx_sgn(gx_u4(iq3xxs_grid[(g >> (16 * i)) & 255]), s);
            q[2 * i + 1] = gx_sgn(gx_u4(iq3xxs_grid[(g >> (16 * i + 8)) & 255]), s >> 4);
        }
    } else if (GXT == 17) {
        const uint g = hf ? r.a.y : r.a.x;
        for (uint i = 0; i < 2; i++) {
            const uint v = (g >> (16 * i)) & 0xFFFF;
            gx_grid8(iq2xs_grid[v & 511], gx_par7(v >> 9), q[2 * i], q[2 * i + 1]);
        }
    } else if (GXT == 22) {
        for (uint i = 0; i < 2; i++) {
            const uint l = 2 * hf + i;
            gx_grid8(iq2s_grid[((r.a.x >> (8 * l)) & 255) | ((r.a.y << (8 - 2 * l)) & 0x300)], r.h.x >> (8 * l), q[2 * i], q[2 * i + 1]);
        }
    } else {
        for (uint i = 0; i < 4; i++) q[i] = 0.0f;
    }
}

// 16 dequantized weights starting at half chunk hc of a row
static inline void gx_w16(device const uchar *row, uint hc, constant gx_mat &w, thread float4 *v) {
    if (GXT == 0) {
        device const float4 *f = (device const float4 *)row + hc * 4;
        for (uint i = 0; i < 4; i++) v[i] = f[i];
        return;
    }
    const gx_raw r = gx_load(row, hc / 2, w);
    gx_q16(r, hc & 1, v);
    const float s = hc & 1 ? r.s1 : r.s0, m = hc & 1 ? r.m1 : r.m0;
    for (uint i = 0; i < 4; i++) v[i] = GX_MIN ? fma(v[i], float4(s), float4(-m)) : v[i] * s;
}

// 32 dequantized weights starting at chunk c of a row: ONE gx_load instead of two.
static inline void gx_w32(device const uchar *row, uint c, constant gx_mat &w, thread float4 *v) {
    if (GXT == 0) {
        device const float4 *f = (device const float4 *)row + c * 8;
        for (uint i = 0; i < 8; i++) v[i] = f[i];
        return;
    }
    const gx_raw r = gx_load(row, c, w);
    gx_q16(r, 0, v);
    gx_q16(r, 1, v + 4);
    for (uint i = 0; i < 4; i++) v[i]     = GX_MIN ? fma(v[i],     float4(r.s0), float4(-r.m0)) : v[i]     * r.s0;
    for (uint i = 0; i < 4; i++) v[4 + i] = GX_MIN ? fma(v[4 + i], float4(r.s1), float4(-r.m1)) : v[4 + i] * r.s1;
}

// ---- y = W x, one token ----------------------------------------------------
// One simdgroup owns GXR rows; lane l walks chunks l, l+32, ... so x is read
// once per GXR rows.
template <uint R>
static inline void gx_mv_rows(device const uchar *wt, device const float *x, device float *y,
                              constant gx_mat &w, uint r0, uint lane, float f = 1.0f) {   // f: a scale of the whole matrix
    float acc[R];
    for (uint r = 0; r < R; r++) acc[r] = 0.0f;
    const uint nc = w.n_in / 32, nr = min(R, w.n_out - r0);
    for (uint c = lane; c < nc; c += 32) {
        float4 xv[8];
        device const float4 *xp = (device const float4 *)x + c * 8;
        for (uint i = 0; i < 8; i++) xv[i] = xp[i];
        float sx0 = 0.0f, sx1 = 0.0f;
        if (GX_MIN) {
            sx0 = dot(xv[0] + xv[1] + xv[2] + xv[3], float4(1.0f));
            sx1 = dot(xv[4] + xv[5] + xv[6] + xv[7], float4(1.0f));
        }
        for (uint r = 0; r < R; r++) {
            device const uchar *row = wt + (ulong)min(r0 + r, w.n_out - 1) * w.row_bytes;
            float4 q[4];
            if (GXT == 0) {
                device const float4 *f = (device const float4 *)row + c * 8;
                float4 t = 0.0f;
                for (uint i = 0; i < 8; i++) t = fma(f[i], xv[i], t);
                acc[r] += t.x + t.y + t.z + t.w;
                continue;
            }
            const gx_raw rw = gx_load(row, c, w);
            gx_q16(rw, 0, q);
            float4 t = q[0] * xv[0];
            for (uint i = 1; i < 4; i++) t = fma(q[i], xv[i], t);
            float a = rw.s0 * (t.x + t.y + t.z + t.w);
            gx_q16(rw, 1, q);
            t = q[0] * xv[4];
            for (uint i = 1; i < 4; i++) t = fma(q[i], xv[4 + i], t);
            a = fma(rw.s1, t.x + t.y + t.z + t.w, a);
            if (GX_MIN) a -= rw.m0 * sx0 + rw.m1 * sx1;
            acc[r] += a;
        }
    }
    for (uint r = 0; r < R; r++) {
        const float v = simd_sum(acc[r]);
        if (lane == 0 && r < nr) y[r0 + r] = v * f;
    }
}
kernel void gx_mv(device const uchar *wt [[buffer(0)]], device const float *x [[buffer(1)]],
                  device float *y [[buffer(2)]], constant gx_mat &w [[buffer(3)]],
                  uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    if (GXR == 4)       gx_mv_rows<4>(wt, x, y, w, tg * 4, lane);
    else if (GXR == 16) gx_mv_rows<16>(wt, x, y, w, tg * 16, lane);
    else                gx_mv_rows<8>(wt, x, y, w, tg * 8, lane);
}
// Vectorized F32 matvec (4 rows/tg, 2 simdgroups, 4 float4/lane) for routers and small F32 projections.
kernel void gx_mv_f32(device const uchar *wt [[buffer(0)]], device const float4 *x [[buffer(1)]],
                      device float *y [[buffer(2)]], constant gx_mat &w [[buffer(3)]],
                      threadgroup float *part [[threadgroup(0)]],
                      uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    device const uchar *p = wt + (ulong)(tg * 4) * w.row_bytes;
    float4 acc[4];
    for (uint r = 0; r < 4; r++) acc[r] = 0.0f;
    for (uint c = (sg * 32 + lane) * 4; c < w.n_in / 4; c += 32 * 2 * 4) {
        float4 v[4], q[4][4];
        for (uint i = 0; i < 4; i++) v[i] = x[c + i];
        for (uint r = 0; r < 4; r++) for (uint i = 0; i < 4; i++)
            q[r][i] = ((device const float4 *)(p + r * (uint)w.row_bytes))[c + i];
        for (uint i = 0; i < 4; i++) for (uint r = 0; r < 4; r++)
            acc[r] = fma(q[r][i], v[i], acc[r]);
    }
    for (uint r = 0; r < 4; r++) {
        const float s = simd_sum(acc[r].x + acc[r].y + acc[r].z + acc[r].w);
        if (lane == 0) part[sg * 4 + r] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < 4) y[tg * 4 + lane] = part[lane] + part[4 + lane];
}

// The same for C tokens at a time: a weight is unpacked once and used C times.
// tg.y = group of C tokens; the last group repeats its last token. x is read
// one half chunk at a time, and every loop over registers is fully unrolled:
// an array indexed at run time goes to memory and costs 5-10x.
#define GX_UNROLL _Pragma("clang loop unroll(full)")
#define GX_LOOP _Pragma("clang loop unroll(disable)")   // unrolled, all its reads would come first and not fit in the registers
template <uint R, uint C>
static inline void gx_mvc_rows(device const uchar *wt, device const float *x, device float *y,
                               constant gx_mat &w, uint r0, uint t0, uint lane) {
    float acc[C][R];
    GX_UNROLL for (uint j = 0; j < C; j++) GX_UNROLL for (uint r = 0; r < R; r++) acc[j][r] = 0.0f;
    const uint nc = w.n_in / 32;
    const uint4 at = min(uint4(t0) + uint4(0, 1, 2, 3), uint4(w.T - 1)) * w.xs;   // fits: n_in <= 32768, T <= 2048
    const uint4 ro = min(uint4(r0) + uint4(0, 1, 2, 3), uint4(w.n_out - 1));
    for (uint c = lane; c < nc; c += 32) {
        gx_raw rw[R];
        if (GXT != 0) {
            GX_UNROLL for (uint r = 0; r < R; r++) rw[r] = gx_load(wt + (ulong)ro[r] * w.row_bytes, c, w);
        }
        GX_UNROLL for (uint hf = 0; hf < 2; hf++) {
            float4 xv[C][4];
            float sx[C];
            GX_UNROLL for (uint j = 0; j < C; j++) {
                device const float4 *xp = (device const float4 *)(x + at[j]) + c * 8 + hf * 4;
                GX_UNROLL for (uint i = 0; i < 4; i++) xv[j][i] = xp[i];
                sx[j] = GX_MIN ? dot(xv[j][0] + xv[j][1] + xv[j][2] + xv[j][3], float4(1.0f)) : 0.0f;
            }
            GX_UNROLL for (uint r = 0; r < R; r++) {
                float4 q[4];
                if (GXT == 0) {
                    device const float4 *f = (device const float4 *)(wt + (ulong)ro[r] * w.row_bytes) + c * 8 + hf * 4;
                    GX_UNROLL for (uint i = 0; i < 4; i++) q[i] = f[i];
                } else gx_q16(rw[r], hf, q);
                const float s = GXT == 0 ? 1.0f : hf ? rw[r].s1 : rw[r].s0, m = hf ? rw[r].m1 : rw[r].m0;
                GX_UNROLL for (uint j = 0; j < C; j++) {
                    float4 t = q[0] * xv[j][0];
                    GX_UNROLL for (uint i = 1; i < 4; i++) t = fma(q[i], xv[j][i], t);
                    float v = s * (t.x + t.y + t.z + t.w);
                    if (GX_MIN) v -= m * sx[j];
                    acc[j][r] += v;
                }
            }
        }
    }
    GX_UNROLL for (uint j = 0; j < C; j++) GX_UNROLL for (uint r = 0; r < R; r++) {
        const float v = simd_sum(acc[j][r]);
        if (lane == 0 && r0 + r < w.n_out && t0 + j < w.T) y[(ulong)(t0 + j) * w.ys + r0 + r] = v;
    }
}
#define GX_MVC(NAME, C) \
kernel void NAME(device const uchar *wt [[buffer(0)]], device const float *x [[buffer(1)]], \
                 device float *y [[buffer(2)]], constant gx_mat &w [[buffer(3)]], \
                 uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) { \
    gx_mvc_rows<4, C>(wt, x, y, w, tg.x * 4, tg.y * C, lane); \
}
GX_MVC(gx_mv2, 2)
GX_MVC(gx_mv4, 4)

// ---- y = W x, one token, 8-bit (GX_MVD=0: gx_mv, gx_mvx) --------------------
// The packed weights are small whole numbers already, so they stay exact; the
// activations become int8 with one scale per 16. A chunk of x is 3 words: 32
// int8, then for each half its scale and minus its sum (for the formats with an
// offset). Patched by sg_dot_patch, never run as compiled: the fma() without a
// minus, 8 a row, are the dot products, every other fma() carries one.
// GXT = 1: the kernel leaves its result in int8 too, as gx_mvd_x would pack it.
constant bool GX_PACKED = GXT == 1;
static inline void gx_i8(thread const float4 *v, thread uint4 *z) {   // 32 values
    float4 p = 0.0f;
    GX_UNROLL for (uint hf = 0; hf < 2; hf++) {
        float4 m4 = 0.0f, t = 0.0f;
        GX_UNROLL for (uint i = 0; i < 4; i++) m4 = max(m4, fabs(v[hf * 4 + i]));
        const float m = max(max(m4.x, m4.y), max(m4.z, m4.w)), inv = m > 0.0f ? 127.0f / m : 0.0f;
        GX_UNROLL for (uint i = 0; i < 4; i++) { const float4 q = rint(v[hf * 4 + i] * inv); z[hf][i] = as_type<uint>(char4(q)); t += q; }
        // the sum of the rounded values: with the exact one the offset would multiply the rounding errors
        p[hf] = m / 127.0f; p[2 + hf] = -(t.x + t.y + t.z + t.w) * (m / 127.0f);
    }
    z[2] = as_type<uint4>(p);
}
// The same with 4 lanes for 16 values: u is float4 number i of the row z.
static inline void gx_i8_lane(device uint *z, uint i, float4 u) {
    const float4 b = fabs(u);
    float m = max(max(b.x, b.y), max(b.z, b.w));
    m = max(m, simd_shuffle_xor(m, ushort(1))); m = max(m, simd_shuffle_xor(m, ushort(2)));
    const float4 q = rint(u * (m > 0.0f ? 127.0f / m : 0.0f));
    float t = q.x + q.y + q.z + q.w;
    t += simd_shuffle_xor(t, ushort(1)); t += simd_shuffle_xor(t, ushort(2));
    device uint *o = z + i / 8 * 12;
    o[i % 8] = as_type<uint>(char4(q));
    if (i % 4 == 0) { const uint hf = i / 4 & 1; o[8 + hf] = as_type<uint>(m / 127.0f); o[10 + hf] = as_type<uint>(-t * (m / 127.0f)); }
}
kernel void gx_mvd_x(device const float4 *x [[buffer(0)]], device uint4 *z [[buffer(1)]], constant uint2 &a [[buffer(2)]],
                     uint2 g [[thread_position_in_grid]]) {   // a: floats, chunks from one row to the next
    float4 v[8]; uint4 o[3];
    GX_UNROLL for (uint i = 0; i < 8; i++) v[i] = x[(ulong)g.y * (a.x / 4) + g.x * 8 + i];
    gx_i8(v, o);
    GX_UNROLL for (uint i = 0; i < 3; i++) z[((ulong)g.y * a.y + g.x) * 3 + i] = o[i];
}
// The same from fp16 rows that lie side by side in fours (gx_packx, df_slot in dflash.metal).
kernel void gx_mvd_xp(device const half4 *x [[buffer(0)]], device uint4 *z [[buffer(1)]], constant uint2 &a [[buffer(2)]],
                      uint2 g [[thread_position_in_grid]]) {
    float4 v[8]; uint4 o[3];
    GX_UNROLL for (uint i = 0; i < 8; i++) v[i] = float4(x[(ulong)(g.y / 4) * a.x + (g.x * 8 + i) * 4 + g.y % 4]);
    gx_i8(v, o);
    GX_UNROLL for (uint i = 0; i < 3; i++) z[((ulong)g.y * a.y + g.x) * 3 + i] = o[i];
}
// 4 weights of 4 bits through a table of 16 bytes. median3(a, b, c), v_med3_u32, is patched into v_perm_b32, which
// Metal has no name for: byte i of the result is byte c[i] of the 8 bytes a:b. A table in memory
// costs a read for each weight, more than the product itself.
static inline uint gx_perm(uint a, uint b, uint c) { return median3(a, b, c); }
// The tables must not be constants for the compiler: it would build them into another instruction.
static inline uint4 gx_nl_bytes(uint zero) {   // zero: 0, unknown to the compiler
    return (GX_FP4 ? uint4(0x03020100u, 0x0C080604u, 0xFDFEFF00u, 0xF4F8FAFCu) : uint4(0xBFAD9881u, 0xF6EADDCFu, 0x26190D01u, 0x71594535u)) ^ zero;
}
static inline uint gx_nlb(uint v, uint4 t) {
    const uint lo = gx_perm(t.y, t.x, v), hi = gx_perm(t.w, t.z, v & 0x07070707u), s = v >> 3 & 0x01010101u, m = (s << 8) - s;
    return (hi & m) | (lo & ~m);
}
static inline uint gx_neg4(uint g, uint s) {   // the 4 bytes of g, negated where s has a bit
    const uint b = mul24(s, 0x204081u) & 0x01010101u;
    return (g ^ ((b << 8) - b)) + b;
}
static inline uint2 gx_grid8b(ulong g, uint s) { return uint2(gx_neg4(uint(g), s & 15), gx_neg4(uint(g >> 32), (s >> 4) & 15)); }
// gx_q16 as bytes
static inline uint4 gx_b16(thread const gx_raw &r, uint hf, uint4 t) {
    if (GX_NIB) {
        const uint4 n = (hf ? r.a >> 4 : r.a) & 0x0F0F0F0Fu;
        if (GXT == 20 || GXT == 23 || GX_FP4) return uint4(gx_nlb(n.x, t), gx_nlb(n.y, t), gx_nlb(n.z, t), gx_nlb(n.w, t));
        if (GXT == 13 || GXT == 6) return n | (((uint4(r.h.x) >> (4 * hf + uint4(0, 1, 2, 3))) & 0x01010101u) << 4);
        if (GXT == 14) return n | (((uint4(hf ? r.h.y : r.h.x) >> uint4(0, 2, 4, 6)) & 0x03030303u) << 4);
        return n;
    }
    if (GXT == 8) return hf ? r.b : r.a;
    if (GXT == 41) return (uint4(r.h.x) >> (4 * hf + uint4(0, 1, 2, 3))) & 0x01010101u;
    if (GXT == 42 || GXT == 142) return (uint4(hf ? r.h.y : r.h.x) >> uint4(0, 2, 4, 6)) & 0x03030303u;
    uint4 o = 0;
    GX_UNROLL for (uint i = 0; i < 2; i++) {
        const uint l = 2 * hf + i;
        uint2 q = 0;
        if (GXT == 19) {
            const uint g = gx_digits(r, l);
            q = uint2((g & 3) | (g & 12) << 6 | (g & 0x30) << 12 | (g & 0xC0) << 18, ((g >> 8) & 3) | (g & 0xC00) >> 2 | (g & 0x3000) << 4 | (g & 0xC000) << 10);
        } else if (GXT == 16) q = gx_grid8b(iq2xxs_grid[(r.a.x >> (8 * l)) & 255], gx_par7((r.h.x >> (7 * l)) & 127));
        else if (GXT == 17) {
            const uint v = ((hf ? r.a.y : r.a.x) >> (16 * i)) & 0xFFFF;
            q = gx_grid8b(iq2xs_grid[v & 511], gx_par7(v >> 9));
        } else if (GXT == 18) {
            const uint g = (hf ? r.a.y : r.a.x) >> (16 * i), sg = gx_par7((r.h.x >> (7 * l)) & 127);
            q = uint2(gx_neg4(iq3xxs_grid[g & 255], sg & 15), gx_neg4(iq3xxs_grid[(g >> 8) & 255], (sg >> 4) & 15));
        } else if (GXT == 22) q = gx_grid8b(iq2s_grid[((r.a.x >> (8 * l)) & 255) | ((r.a.y << (8 - 2 * l)) & 0x300)], (r.h.x >> (8 * l)) & 255);
        if (i == 0) o.xy = q; else o.zw = q;
    }
    return o;
}
// C tokens share each read of the weights: 4 rows x C tokens a group.
template <uint C>
static inline void gx_mvd_sums(thread float (&acc)[4][C], device const uchar *wt, device const uint4 *x, constant gx_mat &w, uint r0, uint t0, uint lane, uint step) {   // acc: minus the sums
    GX_UNROLL for (uint r = 0; r < 4; r++) GX_UNROLL for (uint j = 0; j < C; j++) acc[r][j] = 0.0f;
    const uint nc = w.n_in / 32;
    const uint4 nl = gx_nl_bytes(w.T >> 31);
    for (uint c = lane; c < nc; c += step) {
        uint4 z[C][2];
        float4 p[C];
        float2 pc[C];
        const float pscale = GXT == 2 ? 8.0f : GXT == 6 ? 16.0f : 32.0f;
        GX_UNROLL for (uint j = 0; j < C; j++) {
            device const uint4 *xr = x + (C == 1 ? 0 : (ulong)min(t0 + j, w.T - 1) * nc * 3) + c * 3;
            z[j][0] = xr[0]; z[j][1] = xr[1]; p[j] = as_type<float4>(xr[2]);
            pc[j] = p[j].zw * pscale;
        }
        GX_UNROLL for (uint r = 0; r < 4; r++) {
            const gx_raw rw = gx_load(wt + (ulong)min(r0 + r, w.n_out - 1) * w.row_bytes, c, w);
            GX_UNROLL for (uint hf = 0; hf < 2; hf++) {
                const float4 q = as_type<float4>(gx_b16(rw, hf, nl));
                GX_UNROLL for (uint j = 0; j < C; j++) {
                    const float4 v = as_type<float4>(z[j][hf]);
                    float h = fma(q.x, v.x, 0.0f);
                    h = fma(q.y, v.y, h); h = fma(q.z, v.z, h); h = fma(q.w, v.w, h);
                    acc[r][j] = fma(-(float(as_type<int>(h)) * (hf ? rw.s1 : rw.s0)), p[j][hf], acc[r][j]);
                    if (GXT == 14 || GXT == 2 || GXT == 6) acc[r][j] = fma(-(hf ? rw.s1 : rw.s0), pc[j][hf], acc[r][j]);   // m = 32 s, 16 s, 8 s: -m would be compiled without its minus
                    else if (GX_MIN) acc[r][j] = fma(-(hf ? rw.m1 : rw.m0), p[j][2 + hf], acc[r][j]);
                }
            }
        }
    }
}
template <uint C>
static inline void gx_mvd_rows(device const uchar *wt, device const uint4 *x, device float *y, constant gx_mat &w, uint r0, uint t0, uint lane, float f = 1.0f) {
    float acc[4][C];
    gx_mvd_sums<C>(acc, wt, x, w, r0, t0, lane, 32);
    GX_UNROLL for (uint r = 0; r < 4; r++) GX_UNROLL for (uint j = 0; j < C; j++) {
        const float v = simd_sum(acc[r][j]);
        if (lane == 0 && r0 + r < w.n_out && (C == 1 || t0 + j < w.T)) y[(ulong)(t0 + j) * w.ys + r0 + r] = -v * f;
    }
}
#define GX_MVD(NAME, C) \
kernel void NAME(device const uchar *wt [[buffer(0)]], device const uint4 *x [[buffer(1)]], \
                 device float *y [[buffer(2)]], constant gx_mat &w [[buffer(3)]], \
                 uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) { \
    gx_mvd_rows<C>(wt, x, y, w, tg.x * 4, tg.y * C, lane); \
}
GX_MVD(gx_mvd, 1)
GX_MVD(gx_mvd2, 2)
GX_MVD(gx_mvd4, 4)
GX_MVD(gx_mvd6, 6)
GX_MVD(gx_mvd8, 8)

// Few tokens: the inputs of C tokens are first packed side by side in fp16,
// out[group][col / 4][token], so that one read serves all of them, and R rows
// share each read. R = 12 is the best for C = 4 (8: +5 %, 16: +33 %, registers).
// Sums are fp32: fp16 ones save 4 % and lose LFM2.5's position with very large values.
struct gx_pack_args { uint n, T, xs, C; };
kernel void gx_packx(device const float *x [[buffer(0)]], device half4 *o [[buffer(1)]], constant gx_pack_args &a [[buffer(2)]],
                     uint2 g [[thread_position_in_grid]]) {   // x: col / 4, y: token slot
    const uint t = min(g.y, a.T - 1);
    o[(ulong)(g.y / a.C) * (a.n / 4) * a.C + g.x * a.C + g.y % a.C] = half4(*(device const float4 *)(x + (ulong)t * a.xs + g.x * 4));
}
template <uint R, uint C>
static inline void gx_mvp_rows(device const uchar *wt, device const half4 *x, device float *y,
                               constant gx_mat &w, uint r0, uint t0, uint lane) {
    float acc[R][C];
    GX_UNROLL for (uint r = 0; r < R; r++) GX_UNROLL for (uint j = 0; j < C; j++) acc[r][j] = 0.0f;
    device const half4 *xg = x + (ulong)(t0 / C) * (w.n_in / 4) * C;
    for (uint h = lane; h < w.n_in / 16; h += 32) {   // half chunks
        float4 xv[4][C];
        GX_UNROLL for (uint i = 0; i < 4; i++) {
            device const half4 *xp = xg + (h * 4 + i) * C;
            GX_UNROLL for (uint j = 0; j < C; j++) xv[i][j] = float4(xp[j]);
        }
        GX_UNROLL for (uint r = 0; r < R; r++) {
            float4 f[4];
            gx_w16(wt + (ulong)min(r0 + r, w.n_out - 1) * w.row_bytes, h, w, f);
            GX_UNROLL for (uint j = 0; j < C; j++) {
                float4 t = f[0] * xv[0][j];
                GX_UNROLL for (uint i = 1; i < 4; i++) t = fma(f[i], xv[i][j], t);
                acc[r][j] += (t.x + t.y) + (t.z + t.w);
            }
        }
    }
    GX_UNROLL for (uint r = 0; r < R; r++) GX_UNROLL for (uint j = 0; j < C; j++) {
        const float v = simd_sum(acc[r][j]);
        if (lane == 0 && r0 + r < w.n_out && t0 + j < w.T) y[(ulong)(t0 + j) * w.ys + r0 + r] = v;
    }
}
kernel void gx_mvp(device const uchar *wt [[buffer(0)]], device const half4 *x [[buffer(1)]],
                   device float *y [[buffer(2)]], constant gx_mat &w [[buffer(3)]],
                   uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    gx_mvp_rows<12, 4>(wt, x, y, w, tg.x * 12, tg.y * 4, lane);
}

// ---- Y = X W^T, T tokens ---------------------------------------------------
// TR rows x TT tokens per threadgroup, 32 columns staged as fp16 per step.
// Every thread owns an RB x TB block of the output. Packed fp16 FMAs over row
// pairs; the fp16 accumulators are folded into fp32 ones after every step.
#define GX_K 32
#define GX_KS (GX_K / 4 + 1)   // one spare half4 per row: a power-of-two stride hits the
                               // same threadgroup-memory bank (2.2 -> 3.3 TFLOP/s)
template <uint TR, uint TT, uint RB, uint TB, uint NT>
static inline void gx_tile(device const uchar *wt, device const float *x, device float *y,
                           constant gx_mat &w, uint r0, uint t0, uint tid,
                           threadgroup half4 (*ws)[GX_KS], threadgroup half4 (*xs)[GX_KS]) {
    constexpr uint NRG = TR / RB;
    const uint tr = (tid % NRG) * RB, tt = (tid / NRG) * TB;
    float2 acc[TB][RB / 2];
    for (uint j = 0; j < TB; j++) for (uint i = 0; i < RB / 2; i++) acc[j][i] = 0.0f;
    for (uint k0 = 0; k0 < w.n_in; k0 += GX_K) {
        for (uint c = tid; c < TR * 2; c += NT) {   // half chunks of the weight slice
            const uint r = r0 + c / 2, hf = c & 1;
            float4 v[4];
            if (r < w.n_out) gx_w16(wt + (ulong)r * w.row_bytes, k0 / 16 + hf, w, v);
            else for (uint i = 0; i < 4; i++) v[i] = 0.0f;
            for (uint i = 0; i < 4; i++) ws[c / 2][hf * 4 + i] = half4(v[i]);
        }
        for (uint c = tid; c < TT * 2; c += NT) {
            const uint t = t0 + c / 2, hf = c & 1;
            device const float4 *xp = (device const float4 *)(x + (ulong)t * w.xs + k0 + hf * 16);
            for (uint i = 0; i < 4; i++) xs[c / 2][hf * 4 + i] = t < w.T ? half4(xp[i]) : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        half2 h[TB][RB / 2];
        for (uint j = 0; j < TB; j++) for (uint i = 0; i < RB / 2; i++) h[j][i] = 0.0h;
        for (uint kk = 0; kk < GX_K / 4; kk++) {
            half4 wv[RB];
            for (uint i = 0; i < RB; i++) wv[i] = ws[tr + i][kk];
            for (uint j = 0; j < TB; j++) {
                const half4 xv = xs[tt + j][kk];
                for (uint i = 0; i < RB / 2; i++) {
                    half2 a = h[j][i];
                    a = fma(half2(wv[2 * i].x, wv[2 * i + 1].x), xv.xx, a);
                    a = fma(half2(wv[2 * i].y, wv[2 * i + 1].y), xv.yy, a);
                    a = fma(half2(wv[2 * i].z, wv[2 * i + 1].z), xv.zz, a);
                    a = fma(half2(wv[2 * i].w, wv[2 * i + 1].w), xv.ww, a);
                    h[j][i] = a;
                }
            }
        }
        for (uint j = 0; j < TB; j++) for (uint i = 0; i < RB / 2; i++) acc[j][i] += float2(h[j][i]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint j = 0; j < TB; j++) {
        const uint t = t0 + tt + j;
        if (t >= w.T) break;
        for (uint i = 0; i < RB; i++) {
            const uint r = r0 + tr + i;
            if (r < w.n_out) y[(ulong)t * w.ys + r] = acc[j][i / 2][i & 1];
        }
    }
}
#define GX_MM(NAME, TR, TT, RB, TB, NT) \
kernel void NAME(device const uchar *wt [[buffer(0)]], device const float *x [[buffer(1)]], \
                 device float *y [[buffer(2)]], constant gx_mat &w [[buffer(3)]], \
                 uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup half4 ws[TR][GX_KS]; \
    threadgroup half4 xs[TT][GX_KS]; \
    gx_tile<TR, TT, RB, TB, NT>(wt, x, y, w, tg.x * TR, tg.y * TT, tid, ws, xs); \
}
GX_MM(gx_mm_l, 64, 64, 4, 8, 128)
GX_MM(gx_mm_m, 32, 64, 8, 4, 64)
GX_MM(gx_mm_s, 64, 16, 8, 4, 32)
GX_MM(gx_mm_t, 16, 16, 4, 2, 32)   // few tokens: 4x the groups of gx_mm_s, enough threads to fill the GPU

// ---- graph ops -------------------------------------------------------------
// The 8-bit path of sengine.metal (dot_w, mm_dot) for the weight types here:
// 32 weights a thread become int8 with one scale.
struct gx_dot_args { uint n_in, n_out, T, row, srow, y_stride, gather, pad; };   // dot_args; row: bytes, srow: scales a row
// as in sengine.metal: panels of 64 rows, scales with two spare bits
static inline ulong dot_row(uint r, uint row) { return (ulong)(r & ~63u) * (row / 16) + (r & 63) * 2; }
static inline ulong dot_scale(uint r, uint srow) { return (ulong)(r & ~63u) * srow + (r & 63); }
static inline uint dot_rows(uint n) { return (n + 63) & ~63u; }
constant uint DOT_BASE = 0x4b400000u;
static inline float dot_even(float s) { return as_type<float>(as_type<uint>(s) & ~3u); }
static inline uint dot_at(uint r, uint n) { return (r >> 2 & 1) * (n / 2) + (r >> 3) * 4 + (r & 3); }
kernel void gx_dot_w(device const uchar *wt [[buffer(0)]], device uint4 *z [[buffer(1)]], constant gx_mat &w [[buffer(2)]],
                     constant gx_dot_args &d [[buffer(3)]], device float *zs [[buffer(4)]], uint2 g [[thread_position_in_grid]]) {
    device const uchar *row = wt + (ulong)g.y * w.row_bytes;
    float4 v[8];
    gx_w32(row, g.x, w, v);
    float4 m4 = 0.0f;
    GX_UNROLL for (uint i = 0; i < 8; i++) m4 = max(m4, fabs(v[i]));
    const float m = max(max(m4.x, m4.y), max(m4.z, m4.w)), inv = m > 0.0f ? 127.0f / m : 0.0f;
    uint4 o[2];
    GX_UNROLL for (uint i = 0; i < 8; i++) o[i / 4][i & 3] = as_type<uint>(char4(rint(v[i] * inv)));
    zs[dot_scale(g.y, d.srow) + g.x * 64] = dot_even(m / 127.0f);
    device uint4 *q = z + dot_row(g.y, d.row) + g.x * 128;
    q[0] = o[0]; q[1] = o[1];
}

kernel void gx_embed(device const uchar *wt [[buffer(0)]], device const uint *ids [[buffer(1)]],
                     device float *y [[buffer(2)]], constant gx_mat &w [[buffer(3)]], constant float &scale [[buffer(4)]],
                     uint2 g [[thread_position_in_grid]]) {   // x: half chunk, y: token
    if (g.x * 16 >= w.n_in) return;
    float4 v[4];
    gx_w16(wt + (ulong)ids[g.y] * w.row_bytes, g.x, w, v);
    device float4 *o = (device float4 *)(y + (ulong)g.y * w.ys + g.x * 16);
    for (uint i = 0; i < 4; i++) o[i] = v[i] * scale;
}

// Blockwise Walsh-Hadamard transform of rows (weights stored in a rotated
// basis, "prism.hadamard"): y = H (d * p(x)), or y = d * (H x) with inv set.
// d: signs; p: heads from [hd, nk, rep] to [hd, rep, nk] order when rep > 1.
// One group per block. The block is cut into slices of 128 values, one float4
// per lane: 2 + 5 stages inside a slice, then across the slices a thread holds
// (blocks over 1024: 2 or 4), then across simdgroups through threadgroup memory.
struct gx_had_args { uint n, block, xs, ys, hd, nk, rep, inv; };
kernel void gx_hadamard(device const float *x [[buffer(0)]], device const float *d [[buffer(1)]],
                        device float *y [[buffer(2)]], constant gx_had_args &a [[buffer(3)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]],
                        device uint *z [[buffer(4), function_constant(GX_PACKED)]], threadgroup float4 *st [[threadgroup(0)]]) {
    const uint V = a.block / (128 * nsg);   // slices per thread: k * nsg + sg
    const float norm = 1.0f / sqrt(float(a.block));
    device const float *xr = x + (ulong)tg.y * a.xs;
    device float *yr = y + (ulong)tg.y * a.ys;
    float4 v[4];
    for (uint k = 0; k < 4; k++) {
        v[k] = 0.0f;
        if (k >= V) continue;
        const uint at = tg.x * a.block + (k * nsg + sg) * 128 + lane * 4;
        uint from = at;
        if (a.rep > 1) {
            const uint h = at / a.hd, r = h % a.rep, q = h / a.rep;
            from = (q + a.nk * r) * a.hd + at % a.hd;
        }
        float4 u = *(device const float4 *)(xr + from);
        if (!a.inv) u *= *(device const float4 *)(d + at);
        u = float4(u.x + u.y, u.x - u.y, u.z + u.w, u.z - u.w);
        u = float4(u.xy + u.zw, u.xy - u.zw);
        for (uint b = 1; b < 32; b <<= 1) {
            const float4 o = simd_shuffle_xor(u, ushort(b));
            u = lane & b ? o - u : u + o;
        }
        v[k] = u;
    }
    if (V >= 2) {
        float4 t = v[0]; v[0] = t + v[1]; v[1] = t - v[1];
        t = v[2]; v[2] = t + v[3]; v[3] = t - v[3];
    }
    if (V == 4) {
        float4 t = v[0]; v[0] = t + v[2]; v[2] = t - v[2];
        t = v[1]; v[1] = t + v[3]; v[3] = t - v[3];
    }
    if (nsg > 1) {
        for (uint k = 0; k < V; k++) st[(k * nsg + sg) * 33 + lane] = v[k];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint k = 0; k < V; k++) {
        float4 u = v[k];
        if (nsg > 1) {
            u = 0.0f;
            for (uint j = 0; j < nsg; j++) { const float4 o = st[(k * nsg + j) * 33 + lane]; u += popcount(sg & j) & 1 ? -o : o; }
        }
        u *= norm;
        const uint at = tg.x * a.block + (k * nsg + sg) * 128 + lane * 4;
        if (a.inv) u *= *(device const float4 *)(d + at);
        *(device float4 *)(yr + at) = u;
        if (GX_PACKED) gx_i8_lane(z + (ulong)tg.y * (a.n / 32) * 12, at / 4, u);
    }
}

// Work on one row by a group of any size: thread tid takes the floats tid * 4, (tid + nt) * 4 ..
// A single token's rows get a thread for every four floats (row_group() in genx.m): 32 lanes that
// loop over a row wait for memory at every turn.
struct gx_row { uint tid, nt, lane, sg, sgs; };
#define GX_ROW_ARGS uint tid_ [[thread_index_in_threadgroup]], uint nt_ [[threads_per_threadgroup]], uint lane_ [[thread_index_in_simdgroup]], \
                    uint sg_ [[simdgroup_index_in_threadgroup]], uint sgs_ [[simdgroups_per_threadgroup]]
#define GX_ROW_ARGS2 uint tid_ [[thread_index_in_threadgroup]], uint2 nt2_ [[threads_per_threadgroup]], uint lane_ [[thread_index_in_simdgroup]], \
                     uint sg_ [[simdgroup_index_in_threadgroup]], uint sgs_ [[simdgroups_per_threadgroup]]   // with a uint2 position
#define GX_ROW const gx_row R = { tid_, nt_, lane_, sg_, sgs_ }; threadgroup float2 part[32]
static inline float2 gx_total(float2 v, gx_row R, threadgroup float2 *part) {   // over the whole group
    v = simd_sum(v);
    if (R.sgs == 1) return v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (R.lane == 0) part[R.sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return simd_sum(R.lane < R.sgs ? part[R.lane] : float2(0.0f));
}
static inline float gx_total(float v, gx_row R, threadgroup float2 *part) { return gx_total(float2(v, 0.0f), R, part).x; }
// rows of `n` floats: y = x / rms(x) * w
struct gx_rms_args { uint n, xs, ys, has_w; float eps; };   // has_w: number of weight rows, used in turn
static inline void gx_i8_row(device uint4 *z, ulong at, thread const float4 *v) {
    uint4 o[3];
    gx_i8(v, o);
    GX_UNROLL for (uint i = 0; i < 3; i++) z[at * 3 + i] = o[i];
}
static inline void gx_out(device const float4 *x, device const float4 *w, float s, device float4 *y, device uint4 *z, uint n, uint t, gx_row R) {
    if (GX_PACKED && R.nt < n / 4) {
        for (uint c = R.tid; c < n / 32; c += R.nt) {
            float4 v[8];
            GX_UNROLL for (uint i = 0; i < 8; i++) { v[i] = x[c * 8 + i] * s * w[c * 8 + i]; y[c * 8 + i] = v[i]; }
            gx_i8_row(z, (ulong)t * (n / 32) + c, v);
        }
    } else for (uint i = R.tid; i < n / 4; i += R.nt) {
        const float4 v = x[i] * s * w[i];
        y[i] = v;
        if (GX_PACKED) gx_i8_lane((device uint *)z + (ulong)t * (n / 32) * 12, i, v);
    }
}

kernel void gx_rms(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],
                   device float *y [[buffer(2)]], constant gx_rms_args &a [[buffer(3)]], device uint4 *z [[buffer(10), function_constant(GX_PACKED)]],
                   uint t [[threadgroup_position_in_grid]], GX_ROW_ARGS) {
    GX_ROW;
    device const float4 *xr = (device const float4 *)(x + (ulong)t * a.xs);
    device float4 *yr = (device float4 *)(y + (ulong)t * a.ys);
    device const float4 *wr = (device const float4 *)(w + (a.has_w > 1 ? (ulong)(t % a.has_w) * a.n : 0));
    float s = 0.0f;
    for (uint i = R.tid; i < a.n / 4; i += R.nt) { const float4 v = xr[i]; s += dot(v, v); }
    s = 1.0f / sqrt(gx_total(s, R, part) / float(a.n) + a.eps);
    if (GX_PACKED) { gx_out(xr, wr, s, yr, z, a.n, t, R); return; }
    for (uint i = R.tid; i < a.n / 4; i += R.nt) yr[i] = a.has_w ? xr[i] * s * wr[i] : xr[i] * s;
}

// x += f, then y = x / rms(x) * w: the residual add and the norm after it
kernel void gx_addrms(device float *x [[buffer(0)]], device const float *w [[buffer(1)]],
                      device float *y [[buffer(2)]], constant gx_rms_args &a [[buffer(3)]],
                      device const float *f [[buffer(4)]], constant float &scale [[buffer(5)]], device uint4 *z [[buffer(10), function_constant(GX_PACKED)]],
                      uint t [[threadgroup_position_in_grid]], GX_ROW_ARGS) {
    GX_ROW;
    device float4 *xr = (device float4 *)(x + (ulong)t * a.xs);
    device const float4 *fr = (device const float4 *)(f + (ulong)t * a.xs);
    device float4 *yr = (device float4 *)(y + (ulong)t * a.ys);
    device const float4 *wr = (device const float4 *)w;
    float s = 0.0f;
    for (uint i = R.tid; i < a.n / 4; i += R.nt) { const float4 v = (xr[i] + fr[i]) * scale; xr[i] = v; s += dot(v, v); }
    s = 1.0f / sqrt(gx_total(s, R, part) / float(a.n) + a.eps);
    gx_out(xr, wr, s, yr, z, a.n, t, R);
}

// The same with the norms before the add. has_w: 1 f is normed by wf, 2 plus the row of g normed by wg,
// 4 the sum normed by wp. One step in place of up to five.
kernel void gx_addrms_after(device float *x [[buffer(0)]], device const float *w [[buffer(1)]],
                            device float *y [[buffer(2)]], constant gx_rms_args &a [[buffer(3)]],
                            device const float *f [[buffer(4)]], constant float &scale [[buffer(5)]],
                            device const float *g [[buffer(6)]], device const float4 *wf [[buffer(7)]],
                            device const float4 *wg [[buffer(8)]], device const float4 *wp [[buffer(9)]], device uint4 *z [[buffer(10), function_constant(GX_PACKED)]],
                            uint t [[threadgroup_position_in_grid]], GX_ROW_ARGS) {
    GX_ROW;
    device float4 *xr = (device float4 *)(x + (ulong)t * a.xs), *yr = (device float4 *)(y + (ulong)t * a.ys);
    device const float4 *fr = (device const float4 *)(f + (ulong)t * a.xs), *gr = (device const float4 *)(g + (ulong)t * a.xs);
    device const float4 *wr = (device const float4 *)w;
    const bool nf = a.has_w & 1, ng = a.has_w & 2, np = a.has_w & 4;
    float sf = 1.0f, sg = 1.0f, sp = 1.0f, s = 0.0f;
    if (nf || ng) {
        float2 q = 0.0f;
        for (uint i = R.tid; i < a.n / 4; i += R.nt) {
            const float4 u = fr[i]; q.x += dot(u, u);
            if (ng) { const float4 v = gr[i]; q.y += dot(v, v); }
        }
        if (nf) sf = 1.0f / sqrt(gx_total(q.x, R, part) / float(a.n) + a.eps);
        if (ng) sg = 1.0f / sqrt(gx_total(q.y, R, part) / float(a.n) + a.eps);
    }
#define GX_IT(i) ((nf ? fr[i] * sf * wf[i] : fr[i]) + (ng ? gr[i] * sg * wg[i] : float4(0.0f)))
    if (np) {
        for (uint i = R.tid; i < a.n / 4; i += R.nt) { const float4 v = GX_IT(i); s += dot(v, v); }
        sp = 1.0f / sqrt(gx_total(s, R, part) / float(a.n) + a.eps); s = 0.0f;
    }
    for (uint i = R.tid; i < a.n / 4; i += R.nt) {
        float4 v = GX_IT(i);
        if (np) v = v * sp * wp[i];
        v = (xr[i] + v) * scale; xr[i] = v; s += dot(v, v);
    }
#undef GX_IT
    s = 1.0f / sqrt(gx_total(s, R, part) / float(a.n) + a.eps);
    gx_out(xr, wr, s, yr, z, a.n, t, R);
}

// K/V rows are fp16, or 8-bit: blocks of 32 values, an fp16 scale (the block's
// largest magnitude over 127), 2 bytes of padding, 32 signed codes. gx_qk and
// gx_pair_* are compiled for one of the two (GXT is not a weight type there).
constant bool GX_KQ8 = (GXT & 1) != 0;
// Attention only. Sink: the softmax has one more key per head with this score and a
// value of zero. Rel: scores get a bias read from a table, per token, head and distance.
constant bool GX_SINK = (GXT & 2) != 0;
constant bool GX_REL = (GXT & 4) != 0;
// gx_qk only: pictures in the prompt. A row's place is then three numbers from a table (time, row, column), taken in turn by the pairs.
constant bool GX_P3 = (GXT & 2) != 0;
#define GX_FAR 1024u   // distances in that table, no bias from there on
#define GX_KQ8_BLOCK 36
static inline half4 gx_kv4(device const half *c, ulong row, uint kvd, uint i) {   // i: index of a half4 in the row
    if (!GX_KQ8) return ((device const half4 *)(c + row * kvd))[i];
    device const uchar *b = (device const uchar *)c + (row * (kvd / 32) + i / 8) * GX_KQ8_BLOCK;
    return half4(as_type<char4>(((device const uint *)(b + 4))[i % 8])) * *(device const half *)b;
}
// v: one value per lane, i: its index in the cache, lane = i % 32
static inline void gx_kv_put(device half *c, ulong i, uint lane, float v) {
    if (!GX_KQ8) { c[i] = half(v); return; }
    const half d = half(simd_max(fabs(v)) / 127.0f);
    device uchar *b = (device uchar *)c + i / 32 * GX_KQ8_BLOCK;
    if (lane == 0) *(device half *)b = d;
    b[4 + lane] = as_type<uchar>((char)clamp((int)round(float(d) > 0.0f ? v / float(d) : 0.0f), -127, 127));
}

// Per-head rms norm (optional weight) and rotary embedding, for Q (fp32 out)
// or K/V (rows of the cache). hd <= 512.
struct gx_qk_args { uint hd, xh, xs, yh, ys, pos0, norm, rope, half_out; float eps, mscale; uint rows; float clip, la, lf; };   // rows: y is a cache of that many rows, written at pos % rows
// norm 1, 2: rms with and without weights; 3, 4: L2 norm cut to clip, 4 after weights of each head.
// la > 0: times 1 + la * log(max(1, (pos + 1) / lf))
static inline float gx_tau(uint pos, float la, float lf) { return la > 0.0f ? 1.0f + la * log(max(1.0f, float(pos + 1) / lf)) : 1.0f; }
static inline void gx_qk_body(device const float *x, device const float *w, device const float *inv, device float *y,
                              constant gx_qk_args &a, uint2 tg, gx_row R, threadgroup float2 *part, device const uint4 *p3) {
    device const float *xr = x + (ulong)tg.y * a.xs + tg.x * a.xh;
    const ulong oy = (ulong)(a.rows ? (a.pos0 + tg.y) % a.rows : tg.y) * a.ys + tg.x * a.yh;
    device half *yhf = (device half *)y;
    float s = 1.0f;
    if (a.norm) {
        s = 0.0f;
        for (uint i = R.tid; i < a.hd; i += R.nt) { const float v = a.norm == 4 ? xr[i] * w[tg.x * a.hd + i] : xr[i]; s += v * v; }
        s = gx_total(s, R, part);
        s = a.norm > 2 ? (s > 0.0f ? min(1.0f, a.clip / sqrt(s)) : 1.0f) : 1.0f / sqrt(s / float(a.hd) + a.eps);
    }
    s *= gx_tau(a.pos0 + tg.y, a.la, a.lf);
    // dims [0, rope) are rotated in pairs (i, i + rope/2), the rest pass through
    const uint h2 = a.rope / 2;
    for (uint i = R.tid; i < h2; i += R.nt) {
        float p = xr[i] * s, q = xr[i + h2] * s;
        if (a.norm == 1) { p *= w[i]; q *= w[i + h2]; }
        const float th = float(GX_P3 ? p3[a.pos0 + tg.y][i % 3] : a.pos0 + tg.y) * inv[i], c = cos(th) * a.mscale, sn = sin(th) * a.mscale;
        const float p1 = p * c - q * sn;
        q = p * sn + q * c; p = p1;
        if (a.half_out) { gx_kv_put(yhf, oy + i, R.lane, p); gx_kv_put(yhf, oy + i + h2, R.lane, q); }
        else { y[oy + i] = p; y[oy + i + h2] = q; }
    }
    for (uint i = a.rope + R.tid; i < a.hd; i += R.nt) {
        const float p = a.norm == 1 ? xr[i] * s * w[i] : a.norm == 4 ? xr[i] * s * w[tg.x * a.hd + i] : xr[i] * s;
        if (a.half_out) gx_kv_put(yhf, oy + i, R.lane, p); else y[oy + i] = p;
    }
}
kernel void gx_qk(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],
                  device const float *inv [[buffer(2)]], device float *y [[buffer(3)]],
                  constant gx_qk_args &a [[buffer(4)]], device const uint4 *p3 [[buffer(5), function_constant(GX_P3)]],
                  uint2 tg [[threadgroup_position_in_grid]], GX_ROW_ARGS2) {
    const uint nt_ = nt2_.x;
    GX_ROW;
    gx_qk_body(x, w, inv, y, a, tg, R, part, p3);
}
// Q, K and V in one step: groups (nh + 2 nkv, T)
kernel void gx_qk3(device const float *q [[buffer(0)]], device const float *k [[buffer(1)]], device const float *v [[buffer(2)]],
                   device const float *wq [[buffer(3)]], device const float *wk [[buffer(4)]], device const float *inv [[buffer(5)]],
                   device float *yq [[buffer(6)]], device float *yk [[buffer(7)]], device float *yv [[buffer(8)]],
                   constant gx_qk_args *a [[buffer(9)]], constant uint2 &heads [[buffer(10)]], device const uint4 *p3 [[buffer(11), function_constant(GX_P3)]],
                   uint2 tg [[threadgroup_position_in_grid]], GX_ROW_ARGS2) {
    const uint nt_ = nt2_.x;
    GX_ROW;
    if (tg.x < heads.x) gx_qk_body(q, wq, inv, yq, a[0], tg, R, part, p3);
    else if (tg.x < heads.x + heads.y) gx_qk_body(k, wk, inv, yk, a[1], uint2(tg.x - heads.x, tg.y), R, part, p3);
    else gx_qk_body(v, wk, inv, yv, a[2], uint2(tg.x - heads.x - heads.y, tg.y), R, part, p3);
}

// Causal attention with an online softmax. One threadgroup per (KV head,
// token); its simdgroups are the query heads that share the KV head. Keys are
// staged GX_CH at a time. win > 0: only the last win positions are visible.
struct gx_attn_args { uint hd, nh, nkv, pos0, win; float scale; uint segs, rows, batch, T, gq, ss; };   // rows: length of the K/V ring; a window plus a tile fits; ss: sinks from token to token, 0: the same for all
#define GX_ATTN_MORE device const float *sink [[buffer(5), function_constant(GX_SINK)]], device const half *rel [[buffer(6), function_constant(GX_REL)]]
template <uint NV, uint CH>
static inline void gx_attn_body(device const float *q, device const half *k, device const half *v,
                                device float *y, constant gx_attn_args &a, uint2 tg, uint tid,
                                uint lane, uint sg, uint nt,
                                threadgroup half4 *ks, threadgroup half4 *vs) {
    const uint kvd = a.nkv * a.hd, d4 = a.hd / 4, pos = a.pos0 + tg.y, g = a.nh / a.nkv;
    const uint lo = a.win && pos + 1 > a.win ? pos + 1 - a.win : 0;
    const bool on = lane * NV < d4;
    device const float4 *qh = (device const float4 *)(q + ((ulong)tg.y * a.nh + tg.x * g + sg) * a.hd) + lane * NV;
    float4 qv[NV], acc[NV];
    for (uint i = 0; i < NV; i++) { qv[i] = on ? qh[i] * a.scale : float4(0.0f); acc[i] = 0.0f; }
    float m = -INFINITY, l = 0.0f;
    for (uint k0 = lo; k0 <= pos; k0 += CH) {
        const uint valid = min(CH, pos + 1 - k0), r0 = k0 % a.rows;
        for (uint i = tid; i < valid * d4; i += nt) {
            const uint r = r0 + i / d4;
            const ulong o = (ulong)(r < a.rows ? r : r - a.rows) * kvd + tg.x * a.hd;
            ks[i] = ((device const half4 *)(k + o))[i % d4];
            vs[i] = ((device const half4 *)(v + o))[i % d4];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc[CH];
        float mn = m;
        for (uint c = 0; c < CH; c++) {
            float d = 0.0f;
            if (on) for (uint i = 0; i < NV; i++) d += dot(qv[i], float4(ks[c * d4 + lane * NV + i]));
            d = simd_sum(d);
            sc[c] = c < valid ? d : -INFINITY;
            mn = max(mn, sc[c]);
        }
        const float al = exp(m - mn);
        l *= al;
        for (uint i = 0; i < NV; i++) acc[i] *= al;
        m = mn;
        for (uint c = 0; c < valid; c++) {
            const float p = exp(sc[c] - mn);
            l += p;
            if (on) for (uint i = 0; i < NV; i++) acc[i] += p * float4(vs[c * d4 + lane * NV + i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (on) {
        device float4 *o = (device float4 *)(y + ((ulong)tg.y * a.nh + tg.x * g + sg) * a.hd) + lane * NV;
        for (uint i = 0; i < NV; i++) o[i] = acc[i] / l;
    }
}
#define GX_ATTN(NAME, NV, CH, HD4) \
kernel void NAME(device const float *q [[buffer(0)]], device const half *k [[buffer(1)]], \
                 device const half *v [[buffer(2)]], device float *y [[buffer(3)]], \
                 constant gx_attn_args &a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]], \
                 uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], \
                 uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]]) { \
    threadgroup half4 ks[CH * HD4]; \
    threadgroup half4 vs[CH * HD4]; \
    gx_attn_body<NV, CH>(q, k, v, y, a, tg, tid, lane, sg, nsg * 32, ks, vs); \
}
GX_ATTN(gx_attn_64, 1, 16, 16)
GX_ATTN(gx_attn_128, 1, 16, 32)
GX_ATTN(gx_attn_256, 2, 16, 64)
GX_ATTN(gx_attn_512, 4, 8, 128)

// The same attention with one thread per (query head, key) pair: simdgroup =
// query head, lane = one of 32 keys, so a score needs no sum across lanes. The
// keys of a step are staged, scored, then replaced by their values; each lane
// then owns NV half4 of the output (every 32nd). fp16 products, fp32 sums every 32 dims and
// every 32 keys. The scale goes into q first, which keeps the sums in range.
// A group holds a.gq query heads of one KV head (all of them, if they fit).
// a.segs == 0: tg = (query heads, a.batch tokens), whose rows share the staged keys
// and differ in which they may see. Else the keys of each token are cut into
// segs ranges, tg = (query heads, token * segs + range); each leaves its max, sum and
// unnormalized output in y for gx_attn_merge. a.batch is then 1.
template <uint H4, uint NV, uint SH>
static inline void gx_pair_body(device const float *q, device const half *k, device const half *v,
                                device float *y, constant gx_attn_args &a, device const float *sink, device const half *rel, uint2 tg, uint tid,
                                uint lane, uint sg, uint nt,
                                threadgroup half4 (*st)[SH + 1], threadgroup half4 (*qs)[H4 + 1], threadgroup half (*pw)[34]) {
    const uint kvd = a.nkv * a.hd, g = a.gq, t0 = a.segs ? tg.y / a.segs : tg.y * a.batch, t = t0 + sg / g, h = tg.x * g + sg % g, kh = h / (a.nh / a.nkv);
    const uint pos = a.pos0 + t, last = a.pos0 + min(t0 + a.batch, a.T);
    // this row sees keys [from, pos]; the group stages [lo, hi), all its rows need
    const uint from = a.win && pos + 1 > a.win ? pos + 1 - a.win : 0;
    uint lo = a.win && a.pos0 + t0 + 1 > a.win ? a.pos0 + t0 + 1 - a.win : 0, hi = last;
    if (a.segs) {
        const uint per = ((hi - lo + a.segs - 1) / a.segs + 31) / 32 * 32;
        lo = min(lo + tg.y % a.segs * per, hi);
        hi = min(lo + per, hi);
    }
    const bool live = t < a.T;   // the last group of a tile can have spare rows
    device const float4 *qd = (device const float4 *)(q + ((ulong)t * a.nh + h) * a.hd);
    if (live) for (uint i = lane; i < H4; i += 32) qs[sg][i] = half4(qd[i] * a.scale);
    const bool on = live && lane < H4;
    float4 acc[NV];
    for (uint i = 0; i < NV; i++) acc[i] = 0.0f;
    float m = -1e30f, l = 0.0f;
    if (GX_SINK && !a.segs) { m = sink[min(t, a.T - 1) * a.ss + h]; l = 1.0f; }   // ranges: gx_attn_merge adds it
    if (GX_REL) rel += ((ulong)min(t, a.T - 1) * a.nh + h) * GX_FAR;
    for (uint k0 = lo; k0 < hi; k0 += 32) {
        const uint valid = min(32u, hi - k0), r0 = k0 % a.rows;
        float d = 0.0f;
        for (uint o = 0; o < H4; o += SH) {   // rows wider than SH are staged in parts
            if (o > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < valid * SH; i += nt) {
                const uint r = r0 + i / SH;
                st[i / SH][i % SH] = gx_kv4(k, r < a.rows ? r : r - a.rows, kvd, kh * H4 + o + i % SH);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint c = 0; c < SH; c += 8) {
                half2 s = 0.0h;
                for (uint i = 0; i < 8; i++) {
                    const half4 x = qs[sg][o + c + i], z = st[lane][c + i];
                    s = fma(x.xy, z.xy, s);
                    s = fma(x.zw, z.zw, s);
                }
                d += float(s.x) + float(s.y);
            }
        }
        const bool sees = live && lane < valid && k0 + lane >= from && k0 + lane <= pos;
        if (GX_REL && sees && pos - k0 - lane < GX_FAR) d += float(rel[pos - k0 - lane]);
        const float sc = sees ? d : -1e30f;   // finite: a row can see no key of a step
        const float mn = max(m, simd_max(sc));
        const float p = sees ? exp(sc - mn) : 0.0f;
        pw[sg][lane] = half(p);
        const float al = exp(m - mn);
        l = l * al + simd_sum(p);
        m = mn;
        for (uint i = 0; i < NV; i++) acc[i] *= al;
        for (uint o = 0; o < H4; o += SH) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < valid * SH; i += nt) {
                const uint r = r0 + i / SH;
                st[i / SH][i % SH] = gx_kv4(v, r < a.rows ? r : r - a.rows, kvd, kh * H4 + o + i % SH);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (on) for (uint n = 0; n * 32 < SH; n++) {
                half4 r = 0.0h;
                for (uint c = 0; c < valid; c++) r = fma(half4(pw[sg][c]), st[c][n * 32 + lane], r);
                acc[o / 32 + n] += float4(r);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (a.segs) {
        device float *o = y + ((ulong)tg.y * a.nh + h) * (a.hd + 4);
        if (lane == 0) { o[0] = m; o[1] = l; }
        if (on) for (uint i = 0; i < NV; i++) ((device float4 *)(o + 4))[i * 32 + lane] = acc[i];
    } else if (on) {
        device float4 *o = (device float4 *)(y + ((ulong)t * a.nh + h) * a.hd) + lane;
        for (uint i = 0; i < NV; i++) o[i * 32] = acc[i] / l;
    }
}
#define GX_PAIR(NAME, H4, NV, G, SH) \
kernel void NAME(device const float *q [[buffer(0)]], device const half *k [[buffer(1)]], \
                 device const half *v [[buffer(2)]], device float *y [[buffer(3)]], \
                 constant gx_attn_args &a [[buffer(4)]], GX_ATTN_MORE, uint2 tg [[threadgroup_position_in_grid]], \
                 uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], \
                 uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]]) { \
    threadgroup half4 st[32][SH + 1]; \
    threadgroup half4 qs[G][H4 + 1]; \
    threadgroup half pw[G][34]; \
    gx_pair_body<H4, NV, SH>(q, k, v, y, a, GX_SINK ? sink : 0, GX_REL ? rel : 0, tg, tid, lane, sg, nsg * 32, st, qs, pw); \
}
GX_PAIR(gx_pair_64, 16, 1, 16, 16)
GX_PAIR(gx_pair_128, 32, 1, 16, 32)
GX_PAIR(gx_pair_256, 64, 2, 8, 64)
GX_PAIR(gx_pair_512, 128, 4, 8, 64)   // a whole row would not fit in threadgroup memory

// Attention of a prompt tile: a group is one query head and BT tokens and takes BK keys at a time.
// A thread owns 4 tokens x 8 keys of the scores, then 4 tokens x hd / (BK / 8) dims of the output.
// Operands stay in pairs of fp16 as they are stored, so that each multiply-add does two products, and
// a thread reads all of its share of a part at once: one wait for memory per part, not one per row.
// Scores: SD half4 of a row at a time; values: SV half4 of KV keys. F: the type of the sums
// of the scores. fp16 is a tenth faster, but Gemma, whose scores are not scaled down, predicts text worse with it.
constant bool GX_BOTH = (GXT & 8) != 0;   // the tile is a picture of Gemma: its tokens see each other in both directions
template <typename F, uint H4, uint BT, uint BK, uint SD, uint SV>
static inline void gx_block_body(device const float *q, device const half *k, device const half *v, device float *y,
                                constant gx_attn_args &a, device const float *sink, device const half *rel, uint2 tg, uint tid,
                                threadgroup half4 *st, threadgroup half4 (*qs)[SD + 1], threadgroup half4 (*pw)[BT / 4 + 1], threadgroup float (*rd)[BK / 8]) {
    constexpr uint KB = BK / 8, NT = BT / 4 * KB, KV = BK * SD / SV, NV = H4 / SV, DV = SV / KB, NQ = BT * SD / NT;   // KV: keys at once; DV: a thread's half4 of a part
    static_assert(KV % 32 == 0, "values are summed 32 keys at a time");
    const uint kvd = a.nkv * H4 * 4, h = tg.x, kh = h / (a.nh / a.nkv), t0 = tg.y * BT;
    const uint n32 = a.T == 0 ? 0 : 32;   // 32, but the compiler does not know: with the loop over the values unrolled a thread takes so many registers that fewer groups run
    const uint tb = tid % (BT / 4), kb = tid / (BT / 4);   // block of 4 tokens; block of 8 keys and of dims
    const uint p0 = a.pos0 + t0, hi = a.pos0 + (GX_BOTH ? a.T : min(t0 + BT, a.T)), lo = a.win && p0 + 1 > a.win ? p0 + 1 - a.win : 0;
    float4 acc[4][NV * DV];
    float4 m = -1e30f, l = 0.0f;
    GX_UNROLL for (uint j = 0; j < 4; j++) GX_UNROLL for (uint i = 0; i < NV * DV; i++) acc[j][i] = 0.0f;
    if (GX_SINK) GX_UNROLL for (uint j = 0; j < 4; j++) { m[j] = sink[min(t0 + tb * 4 + j, a.T - 1) * a.ss + h]; l[j] = kb == 0 ? 1.0f : 0.0f; }   // the KB threads of a row add up their l
    GX_LOOP for (uint k0 = lo; k0 < hi; k0 += BK) {
        const uint valid = min(BK, hi - k0), r0 = k0 % a.rows;
        float4 sc[8];
        GX_UNROLL for (uint i = 0; i < 8; i++) sc[i] = 0.0f;
        GX_LOOP for (uint e = 0; e < H4; e += SD) {
            half4 zk[BK * SD / NT], zq[NQ];
            GX_UNROLL for (uint i = 0; i < BK * SD / NT; i++) {
                const uint at = i * NT + tid, r = r0 + min(at / SD, valid - 1);
                zk[i] = gx_kv4(k, r < a.rows ? r : r - a.rows, kvd, kh * H4 + e + at % SD);
            }
            GX_UNROLL for (uint i = 0; i < NQ; i++) {
                const uint at = i * NT + tid, t = min(t0 + at / SD, a.T - 1);
                zq[i] = half4(((device const float4 *)q)[(t * a.nh + h) * H4 + e + at % SD] * a.scale);
            }
            GX_UNROLL for (uint i = 0; i < BK * SD / NT; i++) { const uint at = i * NT + tid; st[at / SD * (SD + 1) + at % SD] = zk[i]; }
            GX_UNROLL for (uint i = 0; i < NQ; i++) { const uint at = i * NT + tid; qs[at / SD][at % SD] = zq[i]; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            vec<F, 2> s[8][4];
            GX_UNROLL for (uint i = 0; i < 8; i++) GX_UNROLL for (uint j = 0; j < 4; j++) s[i][j] = 0;
            GX_LOOP for (uint c = 0; c < SD; c++) {
                half4 x[4], z[8];
                GX_UNROLL for (uint j = 0; j < 4; j++) x[j] = qs[tb * 4 + j][c];
                GX_UNROLL for (uint i = 0; i < 8; i++) z[i] = st[(kb * 8 + i) * (SD + 1) + c];
                GX_UNROLL for (uint i = 0; i < 8; i++) GX_UNROLL for (uint j = 0; j < 4; j++) { s[i][j] = fma(vec<F, 2>(x[j].xy), vec<F, 2>(z[i].xy), s[i][j]); s[i][j] = fma(vec<F, 2>(x[j].zw), vec<F, 2>(z[i].zw), s[i][j]); }
            }
            GX_UNROLL for (uint i = 0; i < 8; i++) GX_UNROLL for (uint j = 0; j < 4; j++) sc[i][j] += float(s[i][j].x) + float(s[i][j].y);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const uint4 pos = p0 + tb * 4 + uint4(0, 1, 2, 3), from = select(uint4(0), pos + 1 - a.win, a.win != 0 && pos + 1 > a.win);
        bool4 sees[8];
        float4 top = -1e30f;
        GX_UNROLL for (uint i = 0; i < 8; i++) {
            const uint at = k0 + kb * 8 + i;
            sees[i] = at < hi && (GX_BOTH || at <= pos) && at >= from;
            if (GX_REL) GX_UNROLL for (uint j = 0; j < 4; j++) if (sees[i][j] && pos[j] - at < GX_FAR) sc[i][j] += float(rel[((ulong)min(t0 + tb * 4 + j, a.T - 1) * a.nh + h) * GX_FAR + pos[j] - at]);
            sc[i] = select(float4(-1e30f), sc[i], sees[i]);
            top = max(top, sc[i]);
        }
        GX_UNROLL for (uint j = 0; j < 4; j++) rd[tb * 4 + j][kb] = top[j];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 mn = m;
        GX_UNROLL for (uint j = 0; j < 4; j++) GX_UNROLL for (uint b = 0; b < KB; b++) mn[j] = max(mn[j], rd[tb * 4 + j][b]);
        const float4 al = exp(m - mn);
        l *= al; m = mn;
        GX_UNROLL for (uint i = 0; i < 8; i++) { const float4 p = select(float4(0.0f), exp(sc[i] - mn), sees[i]); pw[kb * 8 + i][tb] = half4(p); l += p; }
        GX_UNROLL for (uint j = 0; j < 4; j++) GX_UNROLL for (uint i = 0; i < NV * DV; i++) acc[j][i] *= al[j];
        GX_LOOP for (uint c0 = 0; c0 < valid; c0 += KV) GX_UNROLL for (uint e = 0; e < NV; e++) {
            half4 zv[KV * SV / NT];
            GX_UNROLL for (uint i = 0; i < KV * SV / NT; i++) {
                const uint at = i * NT + tid, r = r0 + min(c0 + at / SV, valid - 1);
                zv[i] = gx_kv4(v, r < a.rows ? r : r - a.rows, kvd, kh * H4 + e * SV + at % SV);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            GX_UNROLL for (uint i = 0; i < KV * SV / NT; i++) { const uint at = i * NT + tid; st[at / SV * (SV + 1) + at % SV] = zv[i]; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            GX_LOOP for (uint c1 = 0; c1 < KV; c1 += 32) {
                half4 s[4][DV];
                GX_UNROLL for (uint j = 0; j < 4; j++) GX_UNROLL for (uint i = 0; i < DV; i++) s[j][i] = 0.0h;
                GX_LOOP for (uint c = c1; c < c1 + n32; c += 4) {
                    half4 p[4], x[4][DV];
                    GX_UNROLL for (uint n = 0; n < 4; n++) { p[n] = pw[c0 + c + n][tb]; GX_UNROLL for (uint i = 0; i < DV; i++) x[n][i] = st[(c + n) * (SV + 1) + kb * DV + i]; }
                    GX_UNROLL for (uint n = 0; n < 4; n++) GX_UNROLL for (uint i = 0; i < DV; i++) GX_UNROLL for (uint j = 0; j < 4; j++) s[j][i] = fma(half4(p[n][j]), x[n][i], s[j][i]);
                }
                GX_UNROLL for (uint j = 0; j < 4; j++) GX_UNROLL for (uint i = 0; i < DV; i++) acc[j][e * DV + i] += float4(s[j][i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    GX_UNROLL for (uint j = 0; j < 4; j++) rd[tb * 4 + j][kb] = l[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    GX_UNROLL for (uint j = 0; j < 4; j++) {
        const uint t = t0 + tb * 4 + j;
        float n = 0.0f;
        GX_UNROLL for (uint b = 0; b < KB; b++) n += rd[tb * 4 + j][b];
        device float4 *o = (device float4 *)y + ((ulong)t * a.nh + h) * H4;
        if (t < a.T) GX_UNROLL for (uint e = 0; e < NV; e++) GX_UNROLL for (uint i = 0; i < DV; i++) o[e * SV + kb * DV + i] = acc[j][e * DV + i] / n;
    }
}
#define GX_BLOCK(NAME, F, H4, BT, BK, SD, SV) \
kernel void NAME(device const float *q [[buffer(0)]], device const half *k [[buffer(1)]], device const half *v [[buffer(2)]], device float *y [[buffer(3)]], \
                 constant gx_attn_args &a [[buffer(4)]], GX_ATTN_MORE, uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup half4 st[(BK * SD / SV * (SV + 1) > BK * (SD + 1) ? BK * SD / SV * (SV + 1) : BK * (SD + 1))], qs[BT][SD + 1], pw[BK][BT / 4 + 1]; \
    threadgroup float rd[BT][BK / 8]; \
    gx_block_body<F, H4, BT, BK, SD, SV>(q, k, v, y, a, GX_SINK ? sink : 0, GX_REL ? rel : 0, tg, tid, st, qs, pw, rd); \
}
GX_BLOCK(gx_block_64, half, 16, 32, 128, 4, 16)
GX_BLOCK(gx_block_128, float, 32, 32, 128, 8, 32)
GX_BLOCK(gx_block_256, float, 64, 32, 128, 8, 32)
GX_BLOCK(gx_block_512, float, 128, 32, 128, 8, 32)

// One token or a few, fp16 rows. A lane that reads one piece after the other waits for memory every time, and
// that was most of the time of gx_pair_* here. So a lane reads its 16 bytes of up to 16 keys at once,
// for the GX_GQ query heads that share them, then its 16 bytes of the values. (A whole key per lane is
// slow: 32 cache lines for each read. Keys staged in threadgroup memory: too few groups fit.)
// A group is one simdgroup and takes one range of the keys of one token, as gx_pair_* does with a.segs.
// GX_GQ and GX_ONE's last number (keys at once) are the fastest of 1 to 8 and 8 to 32.
constant uint GX_GQ = GXT >> 3;
// u[c]: this lane's part of the sum for key c. Lanes swap halves until each holds the whole sum of key lane % W.
template <uint W>
static inline float gx_sums(thread float (&u)[W], uint lane) {
    GX_UNROLL for (uint b = W / 2; b > 0; b /= 2) {
        const uint up = lane & b ? ~0u : 0u;   // bits, not ?: on the values, which became branches
        float o[W / 2];
        GX_UNROLL for (uint i = 0; i < b; i++) { const uint x = as_type<uint>(u[i]), z = as_type<uint>(u[i + b]), n = (x ^ z) & up; o[i] = as_type<float>(z ^ n); u[i] = as_type<float>(x ^ n); }
        GX_UNROLL for (uint i = 0; i < b; i++) u[i] += simd_shuffle(o[i], ushort(lane ^ b));
    }
    return u[0];
}
template <uint H4, uint GM, uint MB>
static inline void gx_one_body(device const float *q, device const half *k, device const half *v, device float *y, constant gx_attn_args &a, device const half *rel,
                               uint2 tg, uint lane, threadgroup half (*pw)[34]) {
    constexpr uint NC = H4 / 2, NK = NC < 32 ? NC : 32, NP = NC < 32 ? 1 : NC / 32, NB = NK < MB ? NK : MB;   // NC: 16-byte pieces of a row; NK: keys that a lane reads; NP: pieces a lane owns; NB: keys at once
    const uint h0 = tg.x * GX_GQ, kh = h0 / (a.nh / a.nkv), row = a.nkv * NC, t = tg.y / a.segs, pos = a.pos0 + t;
    const uint from = a.win && pos + 1 > a.win ? pos + 1 - a.win : 0, per = ((pos + 1 - from + a.segs - 1) / a.segs + 31) / 32 * 32;
    const uint lo = min(from + tg.y % a.segs * per, pos + 1), hi = min(lo + per, pos + 1), c0 = lane / NC * NK, me = lane % NC;   // narrow rows: the lanes share the keys too
    device const uint4 *kp = (device const uint4 *)k + kh * NC, *vp = (device const uint4 *)v + kh * NC;
    half4 qv[GM][NP * 2];
    GX_UNROLL for (uint g = 0; g < GM; g++) if (g < GX_GQ) GX_UNROLL for (uint e = 0; e < NP; e++) {
        device const float4 *f = (device const float4 *)q + (t * a.nh + h0 + g) * H4 + (e * 32 + me) * 2;
        qv[g][e * 2] = half4(f[0] * a.scale); qv[g][e * 2 + 1] = half4(f[1] * a.scale);
    }
    float4 acc[GM][NP * 2];
    float m[GM], l[GM];
    GX_UNROLL for (uint g = 0; g < GM; g++) { m[g] = -1e30f; l[g] = 0.0f; GX_UNROLL for (uint i = 0; i < NP * 2; i++) acc[g][i] = 0.0f; }
    GX_LOOP for (uint k0 = lo; k0 < hi; k0 += 32) {
        const uint valid = min(32u, hi - k0), r0 = k0 % a.rows;
        const bool sees = lane < valid;
        float d[GM];
        GX_UNROLL for (uint g = 0; g < GM; g++) d[g] = 0.0f;
        GX_UNROLL for (uint e = 0; e < NP; e++) GX_LOOP for (uint b = 0; b < NK; b += NB) {
            uint4 z[NB];
            GX_UNROLL for (uint c = 0; c < NB; c++) { const uint r = r0 + min(c0 + b + c, valid - 1); z[c] = kp[(r < a.rows ? r : r - a.rows) * row + e * 32 + me]; }
            GX_UNROLL for (uint g = 0; g < GM; g++) if (g < GX_GQ) {
                const half4 x0 = qv[g][e * 2], x1 = qv[g][e * 2 + 1];
                float u[NB];
                GX_UNROLL for (uint c = 0; c < NB; c++) {
                    const half4 z0 = as_type<half4>(z[c].xy), z1 = as_type<half4>(z[c].zw);
                    half2 t = x0.xy * z0.xy;
                    t = fma(x0.zw, z0.zw, t); t = fma(x1.xy, z1.xy, t); t = fma(x1.zw, z1.zw, t);
                    u[c] = float(t.x) + float(t.y);
                }
                float w = gx_sums<NB>(u, lane);   // key b + lane % NB, over NB lanes
                GX_UNROLL for (uint o = NB; o < NK; o *= 2) w += simd_shuffle(w, ushort(lane ^ o));
                if (lane % NK / NB == b / NB) d[g] += w;
            }
        }
        GX_UNROLL for (uint g = 0; g < GM; g++) if (g < GX_GQ) {
            if (GX_REL && sees && pos - k0 - lane < GX_FAR) d[g] += float(rel[(t * a.nh + h0 + g) * GX_FAR + pos - k0 - lane]);
            const float sc = sees ? d[g] : -1e30f, mn = max(m[g], simd_max(sc)), p = sees ? exp(sc - mn) : 0.0f, al = exp(m[g] - mn);
            pw[g][lane] = half(p);
            l[g] = l[g] * al + simd_sum(p);
            m[g] = mn;
            GX_UNROLL for (uint i = 0; i < NP * 2; i++) acc[g][i] *= al;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        GX_UNROLL for (uint e = 0; e < NP; e++) {
            half4 s[GM][2];
            GX_UNROLL for (uint g = 0; g < GM; g++) s[g][0] = s[g][1] = 0.0h;
            GX_LOOP for (uint b = 0; b < NK; b += NB) {
                uint4 z[NB];
                GX_UNROLL for (uint c = 0; c < NB; c++) { const uint r = r0 + min(c0 + b + c, valid - 1); z[c] = vp[(r < a.rows ? r : r - a.rows) * row + e * 32 + me]; }
                GX_UNROLL for (uint g = 0; g < GM; g++) if (g < GX_GQ) GX_UNROLL for (uint c = 0; c < NB; c++) {
                    const half4 p = half4(pw[g][c0 + b + c]);
                    s[g][0] = fma(p, as_type<half4>(z[c].xy), s[g][0]); s[g][1] = fma(p, as_type<half4>(z[c].zw), s[g][1]);
                }
            }
            GX_UNROLL for (uint g = 0; g < GM; g++) GX_UNROLL for (uint i = 0; i < 2; i++) acc[g][e * 2 + i] += float4(s[g][i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    GX_UNROLL for (uint g = 0; g < GM; g++) if (g < GX_GQ) {
        GX_UNROLL for (uint b = NC; b < 32; b *= 2) GX_UNROLL for (uint i = 0; i < 2; i++) acc[g][i] += simd_shuffle(acc[g][i], ushort(lane ^ b));
        device float *o = y + (tg.y * a.nh + h0 + g) * (H4 * 4 + 4);
        if (lane == 0) *(device float2 *)o = float2(m[g], l[g]);
        if (lane < NC) GX_UNROLL for (uint e = 0; e < NP; e++) GX_UNROLL for (uint i = 0; i < 2; i++) ((device float4 *)(o + 4))[(e * 32 + lane) * 2 + i] = acc[g][e * 2 + i];
    }
}
#define GX_ONE(NAME, H4, GM, MB) \
kernel void NAME(device const float *q [[buffer(0)]], device const half *k [[buffer(1)]], device const half *v [[buffer(2)]], device float *y [[buffer(3)]], \
                 constant gx_attn_args &a [[buffer(4)]], device const half *rel [[buffer(6), function_constant(GX_REL)]], \
                 uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup half pw[GM][34]; \
    gx_one_body<H4, GM, MB>(q, k, v, y, a, GX_REL ? rel : 0, tg, lane, pw); \
}
GX_ONE(gx_one_64, 16, 3, 8)
GX_ONE(gx_one_128, 32, 3, 8)
GX_ONE(gx_one_256, 64, 1, 16)   // each query head reads the keys itself: the GPU's cache serves the others
GX_ONE(gx_one_512, 128, 2, 8)

// Combines the ranges: thread (4 floats, token * query heads + query head). It reads all ranges at once, see gx_one_body.
kernel void gx_attn_merge(device const float *part [[buffer(0)]], device float *y [[buffer(1)]],
                          constant gx_attn_args &a [[buffer(2)]], device const float *sink [[buffer(5), function_constant(GX_SINK)]], uint2 g [[thread_position_in_grid]]) {
    const uint st = a.hd + 4, t = g.y / a.nh, h = g.y % a.nh;
    part += (ulong)t * a.segs * a.nh * st;
    float m = GX_SINK ? sink[t * a.ss + h] : -1e30f, l = GX_SINK ? 1.0f : 0.0f;
    float4 z = 0.0f;
    GX_LOOP for (uint s0 = 0; s0 < a.segs; s0 += 16) {
        float2 ml[16]; float4 r[16];
        GX_UNROLL for (uint s = 0; s < 16; s++) {
            device const float *o = part + (min(s0 + s, a.segs - 1) * a.nh + h) * st;
            ml[s] = *(device const float2 *)o; r[s] = ((device const float4 *)(o + 4))[g.x];
        }
        float mn = m;
        GX_UNROLL for (uint s = 0; s < 16; s++) mn = max(mn, ml[s].x);
        const float al = exp(m - mn);
        l *= al; z *= al; m = mn;
        GX_UNROLL for (uint s = 0; s < 16; s++) {
            const float w = s0 + s < a.segs && ml[s].y > 0.0f ? exp(ml[s].x - m) : 0.0f;   // an empty range has sum 0
            l += w * ml[s].y; z += w * r[s];
        }
    }
    ((device float4 *)(y + (ulong)g.y * a.hd))[g.x] = z / l;
}

// elementwise over T rows of n
struct gx_ew_args { uint n, as, bs, ys, op; float s; };
static inline float4 gx_gelu(float4 x) {
    return 0.5f * x * (1.0f + tanh(0.79788456080286535587989211986876f * x * (1.0f + 0.044715f * x * x)));
}
// The gated activations with the result in int8 only: grid (n / 4, rows), groups of 32.
kernel void gx_ewp(device const float *a [[buffer(0)]], device const float *b [[buffer(1)]],
                   constant gx_ew_args &p [[buffer(3)]], device uint *z [[buffer(4)]],
                   uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint i = g.x * 32 + lane;
    const float4 u = i < p.n / 4 ? ((device const float4 *)(a + (ulong)g.y * p.as))[i] : float4(0.0f);
    const float4 v = i < p.n / 4 ? ((device const float4 *)(b + (ulong)g.y * p.bs))[i] : float4(0.0f);
    const float4 r = p.op == 11 ? 16.0f * tanh(clamp(u, 0.0f, 320.0f) / 16.0f) : max(u, 0.0f), w = p.op == 4 || p.op == 11 ? r * r : (p.op == 1 ? u / (1.0f + exp(-u)) : gx_gelu(u)) * v;
    if (i < p.n / 4) gx_i8_lane(z + (ulong)g.y * (p.n / 32) * 12, i, w);
}
// One token of a gated delta layer, the small steps before gdn_seq in one: groups [0, 2 nk + nv) are
// conv1d_seq + SiLU of a head's channels, for queries and keys + t_l2norm; the group after them t_ssm_gates.
struct gx_pre_args { uint head, n_k, n_v; float eps; };
kernel void gx_gdn_pre(device const float *x [[buffer(0)]], device const float4 *w [[buffer(1)]], device packed_float3 *hist [[buffer(2)]],
                       device float4 *y [[buffer(3)]], constant gx_pre_args &a [[buffer(4)]],
                       device const float *ba [[buffer(5)]], device const float *dt [[buffer(6)]], device const float *la [[buffer(7)]],
                       device float *decay [[buffer(8)]], device float *beta [[buffer(9)]],
                       uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    if (tg >= 2 * a.n_k + a.n_v) {
        for (uint h = lane; h < a.n_v; h += 32) {
            beta[h] = 1.0f / (1.0f + exp(-ba[h]));
            const float u = ba[a.n_v + h] + dt[h];
            decay[h] = exp(la[h] * (u > 20.0f ? u : log(1.0f + exp(u))));
        }
        return;
    }
    float4 v[2];   // heads of up to 256
    float s = 0.0f;
    GX_UNROLL for (uint j = 0; j < 2; j++) {
        const uint i = lane + j * 32;
        v[j] = 0.0f;
        if (i >= a.head / 4) continue;
        GX_UNROLL for (uint q = 0; q < 4; q++) {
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
    s = tg < 2 * a.n_k ? 1.0f / sqrt(simd_sum(s) + a.eps) : 1.0f;
    GX_UNROLL for (uint j = 0; j < 2; j++) { const uint i = lane + j * 32; if (i < a.head / 4) y[tg * a.head / 4 + i] = v[j] * s; }
}
// ... and the ones after it: the norm of each head's output times SiLU(z), in int8 for the next matrix. One group a head.
kernel void gx_gdn_post(device const float4 *x [[buffer(0)]], device const float4 *w [[buffer(1)]], device const float4 *g [[buffer(2)]],
                        device uint *z [[buffer(3)]], constant gx_pre_args &a [[buffer(4)]],
                        uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint at = tg * a.head / 4;
    float4 v[2];   // heads of up to 256
    float s = 0.0f;
    GX_UNROLL for (uint j = 0; j < 2; j++) { const uint i = lane + j * 32; v[j] = i < a.head / 4 ? x[at + i] : float4(0.0f); s += dot(v[j], v[j]); }
    s = 1.0f / sqrt(simd_sum(s) / float(a.head) + a.eps);
    GX_UNROLL for (uint j = 0; j < 2; j++) {
        const uint i = lane + j * 32;
        if (i >= a.head / 4) break;
        const float4 u = g[at + i];
        gx_i8_lane(z, at + i, u / (1.0f + exp(-u)) * (v[j] * s * w[i]));
    }
}
kernel void gx_ew(device const float *a [[buffer(0)]], device const float *b [[buffer(1)]],
                  device float *y [[buffer(2)]], constant gx_ew_args &p [[buffer(3)]],
                  uint2 g [[thread_position_in_grid]]) {
    if (g.x * 4 >= p.n) return;
    const float4 u = ((device const float4 *)(a + (ulong)g.y * p.as))[g.x];
    device float4 *o = (device float4 *)(y + (ulong)g.y * p.ys) + g.x;
    if (p.op == 4) { const float4 r = max(u, 0.0f); *o = r * r; return; }
    if (p.op == 11) { const float4 r = 16.0f * tanh(clamp(u, 0.0f, 320.0f) / 16.0f); *o = r * r; return; }   // Mistral 5
    if (p.op == 6) { *o = u * p.s; return; }
    if (p.op == 7) { *o = u / (1.0f + exp(-u)); return; }
    const float4 v = ((device const float4 *)(b + (ulong)g.y * p.bs))[g.x];
    if (p.op == 8) { const float4 t = u + v; *o = t / (1.0f + exp(-t)); return; }
    if (p.op == 0)      *o = u + v;
    else if (p.op == 1) *o = u / (1.0f + exp(-u)) * v;
    else if (p.op == 2) *o = gx_gelu(u) * v;
    else if (p.op == 3) *o = u * v;
    else if (p.op == 5) *o = u / (1.0f + exp(-v));
}

// The first of the largest values. A thread reads 16 at once, and many threads share them: one wait for memory a round.
kernel void gx_argmax(device const float *x [[buffer(0)]], device uint *id [[buffer(1)]], constant uint &n [[buffer(2)]],
                      uint tid [[thread_index_in_threadgroup]], uint nt [[threads_per_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
    threadgroup float2 best[32];
    float m = -INFINITY; uint mi = 0;
    for (uint i = tid * 16; i < n; i += nt * 16) {
        float4 v[4];
        GX_UNROLL for (uint j = 0; j < 4; j++) v[j] = i + j * 4 + 3 < n ? *(device const float4 *)(x + i + j * 4) : float4(-INFINITY);
        if (i + 16 > n) for (uint k = i; k < n; k++) v[(k - i) / 4][(k - i) % 4] = x[k];
        const float4 w = max(max(v[0], v[1]), max(v[2], v[3]));
        const float b = max(max(w.x, w.y), max(w.z, w.w));
        if (b > m) {
            m = b;
            uint at = 16;
            GX_UNROLL for (int j = 3; j >= 0; j--) GX_UNROLL for (int k = 3; k >= 0; k--) at = v[j][k] == b ? uint(j * 4 + k) : at;
            mi = i + at;
        }
    }
    const float s = simd_max(m);
    const uint si = simd_min(m == s ? mi : 0xFFFFFFFFu);
    if (lane == 0) best[sg] = float2(s, as_type<float>(si));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid != 0) return;
    float2 b = best[0];
    for (uint i = 1; i < nsg; i++) if (best[i].x > b.x || (best[i].x == b.x && as_type<uint>(best[i].y) < as_type<uint>(b.y))) b = best[i];
    id[0] = as_type<uint>(b.y);
}

// ---- mixture of experts ----------------------------------------------------
// One simdgroup per token: gate probabilities, top-k by probability + bias,
// weights of the chosen experts.
struct gx_moe_args { uint n_exp, k, T, sigmoid, bias, norm; float scale; uint tt, tr, n_ff, n_embd, dbias; };
kernel void gx_route(device const float *logit [[buffer(0)]], device const float *bias [[buffer(1)]],
                     device uint *ids [[buffer(2)]], device float *wts [[buffer(3)]], constant gx_moe_args &a [[buffer(4)]],
                     device atomic_uint *use [[buffer(5)]],
                     uint t [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    float p[16], s[16];   // up to 512 experts
    device const float *l = logit + (ulong)t * a.n_exp;
    const uint n = a.n_exp / 32;
    float mx = -INFINITY, sum = 0.0f;
    for (uint i = 0; i < n; i++) { p[i] = l[i * 32 + lane]; mx = max(mx, p[i]); }
    if (a.sigmoid) for (uint i = 0; i < n; i++) p[i] = 1.0f / (1.0f + exp(-p[i]));
    else {
        mx = simd_max(mx);
        for (uint i = 0; i < n; i++) { p[i] = exp(p[i] - mx); sum += p[i]; }
        sum = simd_sum(sum);
        for (uint i = 0; i < n; i++) p[i] /= sum;
    }
    for (uint i = 0; i < n; i++) s[i] = a.bias ? p[i] + bias[i * 32 + lane] : p[i];
    float w[16], ws = 0.0f;
    for (uint j = 0; j < a.k; j++) {
        float b = -INFINITY; uint bi = 0;
        for (uint i = 0; i < n; i++) if (s[i] > b) { b = s[i]; bi = i; }
        const float gb = simd_max(b);
        const uint raw_win = simd_min(b == gb ? bi * 32 + lane : 0xffffffffu);
        const uint win = raw_win < a.n_exp ? raw_win : 0u;
        w[j] = raw_win < a.n_exp ? simd_sum(win % 32 == lane ? p[win / 32] : 0.0f) : 0.0f;
        if (win % 32 == lane) s[win / 32] = -INFINITY;
        ws += w[j];
        if (lane == 0) { ids[t * a.k + j] = win; atomic_fetch_add_explicit(&use[win], 1u, memory_order_relaxed); }
    }
    const float inv_ws = ws > 0.0f ? 1.0f / ws : 0.0f;
    if (lane == 0) for (uint j = 0; j < a.k; j++) wts[t * a.k + j] = (a.norm ? w[j] * inv_ws : w[j]) * a.scale;
}
// token lists per expert: rank within the expert, then offsets and tiles
kernel void gx_moe_count(device const uint *ids [[buffer(0)]], device atomic_uint *cnt [[buffer(1)]],
                         device uint *slot [[buffer(2)]], constant gx_moe_args &a [[buffer(4)]],
                         uint i [[thread_position_in_grid]]) {
    if (i < a.T * a.k) slot[i] = atomic_fetch_add_explicit(&cnt[ids[i]], 1u, memory_order_relaxed);
}
struct gx_xtile { uint e, s0, cnt, pad; };
// Experts with at least least tokens go through the 8-bit path (gx_dotx) in batches of per[] experts, one
// size for matrices with n_ff rows and one for n_embd: dt their tiles, with the number in ex in place of the
// expert, first the first tile of each number, xi 6 words a batch: groups to unpack and to multiply.
struct gx_xd_args { uint least, per[2], batches[2], in32[2], out[2]; };
kernel void gx_moe_tiles(device uint *cnt [[buffer(0)]], device uint *off [[buffer(1)]], device gx_xtile *tiles [[buffer(2)]],
                         device uint *ind [[buffer(3)]], constant gx_moe_args &a [[buffer(4)]], constant gx_xd_args &d [[buffer(5)]],
                         device gx_xtile *dt [[buffer(6)]], device uint *ex [[buffer(7)]], device uint *first [[buffer(8)]], device uint *xi [[buffer(9)]],
                         uint tid [[thread_position_in_grid]]) {
    if (tid != 0) return;
    uint o = 0, n = 0, g = 0, m = 0;
    for (uint e = 0; e < a.n_exp; e++) {
        const uint c = cnt[e];
        off[e] = o;
        if (c >= d.least) {
            ex[g] = e; first[g] = m;
            for (uint s = 0; s < c; s += 32) { gx_xtile x; x.e = g; x.s0 = o + s; x.cnt = min(32u, c - s); x.pad = 0; dt[m++] = x; }
            g++;
        } else for (uint s = 0; s < c; s += a.tt) { gx_xtile x; x.e = e; x.s0 = o + s; x.cnt = min(a.tt, c - s); x.pad = 0; tiles[n++] = x; }
        o += c;
        cnt[e] = 0;
    }
    ind[0] = (a.n_ff + a.tr - 1) / a.tr; ind[1] = n; ind[2] = 1;
    ind[3] = (a.n_embd + a.tr - 1) / a.tr; ind[4] = n; ind[5] = 1;
    first[g] = m;
    for (uint k = 0, q = 0; k < 2; k++) for (uint b = 0; b < d.batches[k]; b++, q += 6) {
        const uint g0 = min(g, b * d.per[k]), g1 = min(g, g0 + d.per[k]);
        xi[q] = (d.in32[k] + 7) / 8; xi[q + 1] = (d.out[k] + 7) / 8; xi[q + 2] = g1 - g0;
        xi[q + 3] = (d.out[k] + 127) / 128; xi[q + 4] = first[g1] - first[g0]; xi[q + 5] = 1;
    }
}
kernel void gx_moe_slots(device const uint *ids [[buffer(0)]], device const uint *off [[buffer(1)]],
                         device uint *slot [[buffer(2)]], device uint *tok [[buffer(3)]], constant gx_moe_args &a [[buffer(4)]],
                         uint i [[thread_position_in_grid]]) {
    if (i >= a.T * a.k) return;
    const uint s = off[ids[i]] + slot[i];
    slot[i] = s; tok[s] = i / a.k;
}
// Experts live in a VRAM pool or a host pool; at[e] is the slot, bit 31 = host. While
// one token at a time is written, bit 30 = a copy in memory only long blocks need (ap).
static inline device const uchar *gx_expert(device const uchar *vp, device const uchar *hp, device const uint *at, uint e, ulong stride) {
    const uint s = at[e];
    return (s >> 31 ? hp : vp) + (ulong)(s & 0x7fffffffu) * stride;
}
static inline device const uchar *gx_expert1(device const uchar *vp, device const uchar *hp, device const uchar *ap, device const uint *at, uint e, ulong stride, uint slot_y = 0, bool by_y = false) {
    const uint s = at[e];
    return (s >> 31 ? hp + (ulong)(by_y ? slot_y : (s & 0x3fffffffu)) * stride
                    : (s >> 30 ? ap : vp) + (ulong)(s & 0x3fffffffu) * stride);
}
// Copies the host experts a tile uses into the VRAM stage, 16 KiB per
// threadgroup: wide reads run at link speed, the unpacking reads of gx_mmx
// do not. y: expert.
kernel void gx_fetch(device const uint4 *hp [[buffer(0)]], device uint4 *st [[buffer(1)]], device const uint *at [[buffer(2)]],
                     device const uint *cnt [[buffer(3)]], constant ulong &stride [[buffer(5)]],
                     uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint s = at[tg.y];
    if (!(s >> 31) || cnt[tg.y] == 0) return;
    const ulong base = (ulong)(s & 0x7fffffffu) * (stride / 16), n = stride / 16;
    for (uint i = tid; i < 1024; i += 64) {
        const ulong k = (ulong)tg.x * 1024 + i;
        if (k < n) st[base + k] = hp[base + k];
    }
}
// Single-token / speculative cold expert fetch: copies only the chosen host experts
// (ids[tg.y]) into VRAM stage slot tg.y using coalesced 16 KiB uint4 bursts
// (full PCIe speed) so gx_mvxd runs 100% out of VRAM.
kernel void gx_fetch1(device const uint4 *hp [[buffer(0)]], device uint4 *st [[buffer(1)]], device const uint *at [[buffer(2)]],
                      device const uint *ids [[buffer(3)]], constant ulong &stride [[buffer(4)]],
                      uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint e = ids[tg.y];
    const uint s = at[e];
    if (!(s >> 31)) return;
    const ulong sbase = (ulong)(s & 0x7fffffffu) * (stride / 16), dbase = (ulong)tg.y * (stride / 16), n = stride / 16;
    for (uint i = tid; i < 1024; i += 64) {
        const ulong k = (ulong)tg.x * 1024 + i;
        if (k < n) st[dbase + k] = hp[sbase + k];
    }
}
// tile product for one expert's tokens; flags bit 0: x rows gathered by tok[],
// bit 1: sc has a scale for each expert (some formats store weights far too large for fp16 products)
kernel void gx_mmx(device const uchar *wt [[buffer(0)]], device const float *x [[buffer(1)]],
                   device float *y [[buffer(2)]], constant gx_mat &w [[buffer(3)]], device const gx_xtile *tiles [[buffer(4)]],
                   device const uint *tok [[buffer(5)]], constant ulong &stride [[buffer(6)]],
                   device const uchar *hp [[buffer(7)]], device const uint *at [[buffer(8)]], device const float *sc [[buffer(9)]],
                   uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint TR = 64, TT = 32, RB = 4, TB = 8, NT = 64;
    threadgroup half4 ws[TR][GX_KS];
    threadgroup half4 xs[TT][GX_KS];
    const gx_xtile e = tiles[tg.y];
    device const uchar *we = gx_expert(wt, hp, at, e.e, stride);
    const float f = w.flags & 2 ? sc[e.e] : 1.0f;
    const uint r0 = tg.x * TR, tr = (tid % (TR / RB)) * RB, tt = (tid / (TR / RB)) * TB;
    float2 acc[TB][RB / 2];
    for (uint j = 0; j < TB; j++) for (uint i = 0; i < RB / 2; i++) acc[j][i] = 0.0f;
    device const float *xr = 0;
    if (tid / 2 < e.cnt) xr = x + (ulong)(w.flags & 1 ? tok[e.s0 + tid / 2] : e.s0 + tid / 2) * w.xs;
    for (uint k0 = 0; k0 < w.n_in; k0 += GX_K) {
        for (uint c = tid; c < TR * 2; c += NT) {
            const uint r = r0 + c / 2, hf = c & 1;
            float4 v[4];
            if (r < w.n_out) gx_w16(we + (ulong)r * w.row_bytes, k0 / 16 + hf, w, v);
            else for (uint i = 0; i < 4; i++) v[i] = 0.0f;
            for (uint i = 0; i < 4; i++) ws[c / 2][hf * 4 + i] = half4(v[i] * f);
        }
        {
            const uint hf = tid & 1;
            const bool on = tid / 2 < e.cnt;
            for (uint i = 0; i < 4; i++) xs[tid / 2][hf * 4 + i] = on ? half4(((device const float4 *)(xr + k0 + hf * 16))[i]) : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        half2 h[TB][RB / 2];
        for (uint j = 0; j < TB; j++) for (uint i = 0; i < RB / 2; i++) h[j][i] = 0.0h;
        for (uint kk = 0; kk < GX_K / 4; kk++) {
            half4 wv[RB];
            for (uint i = 0; i < RB; i++) wv[i] = ws[tr + i][kk];
            for (uint j = 0; j < TB; j++) {
                const half4 xv = xs[tt + j][kk];
                for (uint i = 0; i < RB / 2; i++) {
                    half2 q = h[j][i];
                    q = fma(half2(wv[2 * i].x, wv[2 * i + 1].x), xv.xx, q);
                    q = fma(half2(wv[2 * i].y, wv[2 * i + 1].y), xv.yy, q);
                    q = fma(half2(wv[2 * i].z, wv[2 * i + 1].z), xv.zz, q);
                    q = fma(half2(wv[2 * i].w, wv[2 * i + 1].w), xv.ww, q);
                    h[j][i] = q;
                }
            }
        }
        for (uint j = 0; j < TB; j++) for (uint i = 0; i < RB / 2; i++) acc[j][i] += float2(h[j][i]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint j = 0; j < TB && tt + j < e.cnt; j++)
        for (uint i = 0; i < RB; i++) {
            const uint r = r0 + tr + i;
            if (r < w.n_out) y[(ulong)(e.s0 + tt + j) * w.ys + r] = acc[j][i / 2][i & 1];
        }
}
// The 8-bit path for experts. gx_dot_w for the experts ex[a.pad..], one after another in z.
kernel void gx_dot_wx(device const uchar *wt [[buffer(0)]], device uint4 *z [[buffer(1)]], constant gx_mat &w [[buffer(2)]],
                      constant gx_dot_args &d [[buffer(3)]], device float *zs [[buffer(4)]], device const uint *ex [[buffer(5)]], constant ulong &stride [[buffer(6)]],
                      device const uchar *hp [[buffer(7)]], device const uint *at [[buffer(8)]], device const float *sc [[buffer(9)]], uint3 g [[thread_position_in_grid]]) {
    if (g.x >= d.n_in / 32 || g.y >= d.n_out) return;
    const uint e = ex[d.pad + g.z];
    device const uchar *row = gx_expert(wt, hp, at, e, stride) + (ulong)g.y * w.row_bytes;
    float4 v[8];
    gx_w32(row, g.x, w, v);
    float4 m4 = 0.0f;
    GX_UNROLL for (uint i = 0; i < 8; i++) m4 = max(m4, fabs(v[i]));
    const float m = max(max(m4.x, m4.y), max(m4.z, m4.w)), inv = m > 0.0f ? 127.0f / m : 0.0f;
    uint4 o[2];
    GX_UNROLL for (uint i = 0; i < 8; i++) o[i / 4][i & 3] = as_type<uint>(char4(rint(v[i] * inv)));
    const uint r = g.z * dot_rows(d.n_out) + g.y;
    zs[dot_scale(r, d.srow) + g.x * 64] = dot_even(m / 127.0f * (w.flags & 2 ? sc[e] : 1.0f));
    device uint4 *q = z + dot_row(r, d.row) + g.x * 128;
    q[0] = o[0]; q[1] = o[1];
}
// mm_dotg of sengine.metal, one group for 128 rows of an expert and a tile of up to 32 of its tokens.
// NEVER run this as compiled: the 512 fma() calls work on packed int8 and are patched into dot products.
kernel void gx_dotx(device const uint4 *w [[buffer(0)]], device const uint4 *x [[buffer(1)]], device float *y [[buffer(2)]],
                    constant gx_dot_args &a [[buffer(3)]], device const float *ws [[buffer(4)]], device const float *xs [[buffer(5)]],
                    device const gx_xtile *tiles [[buffer(6)]], device const uint *tok [[buffer(7)]], device const uint *from [[buffer(8)]],
                    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const gx_xtile e = tiles[from[a.pad] + tg.y];
    threadgroup float4 lw[8 * 32], lx[8 * 8], sw[32], sx[8];
    const uint r0 = tg.x * 128, tr = tid % 16, tt = tid / 16, nb = a.n_in / 32, hf = tid & 1;
    device const uint4 *wp[2]; device const float *wsp[2];
    GX_UNROLL for (uint q = 0; q < 2; q++) {
        const uint r = (e.e - a.pad) * dot_rows(a.n_out) + min(r0 + q * 64, (a.n_out - 1) & ~63u);
        wp[q] = w + dot_row(r, a.row) + tid; wsp[q] = ws + dot_scale(r, a.srow) + tid;
    }
    const uint rt = e.s0 + min(tid / 2, e.cnt - 1), xt = a.gather & 1 ? tok[rt] : rt;
    device const uint4 *xp = x + (ulong)xt * (a.row / 16) + hf;
    device const float *xsp = xs + (ulong)xt * a.srow;
    float acc[8][8];
    GX_UNROLL for (uint j = 0; j < 8; j++) GX_UNROLL for (uint i = 0; i < 8; i++) acc[j][i] = 0.0f;
    for (uint b = 0; b < nb; b++) {
        float4 vw[4]; float s0[2];
        GX_UNROLL for (uint q = 0; q < 4; q++) vw[q] = as_type<float4>(wp[q / 2][b * 128 + (q & 1) * 64]);
        GX_UNROLL for (uint q = 0; q < 2; q++) s0[q] = wsp[q][b * 64];
        const float4 vx = as_type<float4>(xp[b * 2]); const float s1 = xsp[b];
        GX_UNROLL for (uint i = 0; i < 4; i++) ((threadgroup float *)lx)[(hf * 4 + i) * 32 + dot_at(tid / 2, 32)] = vx[i];
        if (hf == 0) ((threadgroup float *)sx)[dot_at(tid / 2, 32)] = s1;
        GX_UNROLL for (uint q = 0; q < 4; q++) GX_UNROLL for (uint i = 0; i < 4; i++) ((threadgroup float *)lw)[(hf * 4 + i) * 128 + dot_at(tid / 2 + q * 32, 128)] = vw[q][i];
        GX_UNROLL for (uint q = 0; q < 2; q++) ((threadgroup float *)sw)[dot_at(tid + q * 64, 128)] = s0[q];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // A real loop, one of its steps for all 64 sums: unrolled, the compiler makes one sum after the
        // other, eight products that wait for each other, and needs 220 registers in place of 168.
        const float base = as_type<float>(DOT_BASE | a.T >> 31);   // not a constant to the compiler
        float h[8][8];
        GX_UNROLL for (uint j = 0; j < 8; j++) GX_UNROLL for (uint i = 0; i < 8; i++) h[j][i] = base;
        _Pragma("clang loop unroll(disable)") for (uint k = 0; k < 8; k++) {
            const float4 w0 = lw[k * 32 + tr], w1 = lw[k * 32 + 16 + tr], x0 = lx[k * 8 + tt], x1 = lx[k * 8 + 4 + tt];
            GX_UNROLL for (uint j = 0; j < 8; j++) { const float xv = j < 4 ? x0[j & 3] : x1[j & 3];
                GX_UNROLL for (uint i = 0; i < 8; i++) h[j][i] = fma(i < 4 ? w0[i & 3] : w1[i & 3], xv, h[j][i]); }
        }
        const float4 cw[2] = { sw[tr], sw[16 + tr] }, cx[2] = { sx[tt], sx[4 + tt] }, cb[2] = { cw[0] * base, cw[1] * base };
        GX_UNROLL for (uint j = 0; j < 8; j++) GX_UNROLL for (uint i = 0; i < 8; i++) {
            const float p = fma(-h[j][i], cw[i / 4][i & 3], cb[i / 4][i & 3]);   // minus the sum
            acc[j][i] = fma(-p, cx[j / 4][j & 3], acc[j][i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    GX_UNROLL for (uint j = 0; j < 8; j++) if (tt * 8 + j < e.cnt) {
        device float *o = y + (ulong)(e.s0 + tt * 8 + j) * a.y_stride + r0 + tr * 8;
        GX_UNROLL for (uint i = 0; i < 8; i++) if (r0 + tr * 8 + i < a.n_out) o[i] = acc[j][i];
    }
}
// one token: grid (rows / 4, k), expert of slot j = ids[j]; flags bit 0: x is
// the same row for every slot
kernel void gx_mvx(device const uchar *wt [[buffer(0)]], device const float *x [[buffer(1)]],
                   device float *y [[buffer(2)]], constant gx_mat &w [[buffer(3)]], device const uint *ids [[buffer(4)]],
                   device const uchar *ap [[buffer(5)]], constant ulong &stride [[buffer(6)]], device const uchar *hp [[buffer(7)]], device const uint *at [[buffer(8)]], device const float *sc [[buffer(9)]],
                   uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    gx_mv_rows<4>(gx_expert1(wt, hp, ap, at, ids[tg.y], stride, tg.y, (w.flags & 4) != 0), x + (w.flags & 1 ? tg.y / w.T : tg.y) * w.xs, y + tg.y * w.ys, w, tg.x * 4, lane, w.flags & 2 ? sc[ids[tg.y]] : 1.0f);
}
kernel void gx_mvdw(device const uchar *wt [[buffer(0)]], device const uint4 *x [[buffer(1)]], device float *y [[buffer(2)]], constant gx_mat &w [[buffer(3)]],
                    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 half_of[1];
    float acc[4][1];
    gx_mvd_sums<1>(acc, wt, x, w, tg.x * 4, 0, tid, 64);
    float4 v;
    GX_UNROLL for (uint r = 0; r < 4; r++) v[r] = simd_sum(acc[r][0]);
    if (sg == 0 && lane == 0) half_of[0] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 1 && lane == 0) { v += half_of[0]; GX_UNROLL for (uint r = 0; r < 4; r++) if (tg.x * 4 + r < w.n_out) y[tg.x * 4 + r] = -v[r]; }
}
kernel void gx_mvxd(device const uchar *wt [[buffer(0)]], device const uint4 *x [[buffer(1)]],
                    device float *y [[buffer(2)]], constant gx_mat &w [[buffer(3)]], device const uint *ids [[buffer(4)]],
                    device const uchar *ap [[buffer(5)]], constant ulong &stride [[buffer(6)]], device const uchar *hp [[buffer(7)]], device const uint *at [[buffer(8)]], device const float *sc [[buffer(9)]],
                    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    gx_mvd_rows<1>(gx_expert1(wt, hp, ap, at, ids[tg.y], stride, tg.y, (w.flags & 4) != 0), x + (w.flags & 1 ? tg.y / w.T : tg.y) * (w.n_in / 32 * 3), y + tg.y * w.ys, w, tg.x * 4, 0, lane, w.flags & 2 ? sc[ids[tg.y]] : 1.0f);
}
// The expert's activation between its matrices, a thread per (4 dims, chosen
// expert): gate and up rows, with a bias for each expert if there is one.
struct gx_xact_args { uint n, T, gs, us, ys, op, bias; };
kernel void gx_xact(device const float *gt [[buffer(0)]], device const float *up [[buffer(1)]], device float *y [[buffer(2)]],
                    constant gx_xact_args &a [[buffer(3)]], device const uint *ids [[buffer(4)]], device const uint *slot [[buffer(5)]],
                    device const float *gb [[buffer(6)]], device const float *ub [[buffer(7)]], uint2 g [[thread_position_in_grid]]) {
    if (g.x * 4 >= a.n) return;
    const ulong s = a.T == 1 ? g.y : slot[g.y];
    float4 u = ((device const float4 *)(gt + s * a.gs))[g.x], v = ((device const float4 *)(up + s * a.us))[g.x];
    if (a.bias) {
        const ulong e = (ulong)ids[g.y] * a.n;
        u += ((device const float4 *)(gb + e))[g.x]; v += ((device const float4 *)(ub + e))[g.x];
    }
    float4 r;
    if (a.op == 1) r = u / (1.0f + exp(-u)) * v;
    else if (a.op == 2) r = gx_gelu(u) * v;
    else if (a.op == 9) { u = min(u, 7.0f); r = u / (1.0f + exp(-1.702f * u)) * (clamp(v, -7.0f, 7.0f) + 1.0f); }   // gpt-oss
    else r = 4.0f * tanh(u / 4.0f) / (1.0f + exp(-u)) * 25.0f * tanh(v / 25.0f);   // Inkling 2
    ((device float4 *)(y + s * a.ys))[g.x] = r;
}
kernel void gx_moe_comb(device const float *e [[buffer(0)]], device const uint *slot [[buffer(1)]],
                        device const float *wts [[buffer(2)]], device float *y [[buffer(3)]], constant gx_moe_args &a [[buffer(4)]],
                        device const uint *ids [[buffer(5)]], device const float *b [[buffer(6)]],
                        uint2 g [[thread_position_in_grid]]) {
    if (g.x * 4 >= a.n_embd) return;
    float4 s = 0.0f;
    for (uint j = 0; j < a.k; j++) {
        const uint sl = a.T == 1 ? j : slot[g.y * a.k + j];
        float4 v = ((device const float4 *)(e + (ulong)sl * a.n_embd))[g.x];
        if (a.dbias) v += ((device const float4 *)(b + (ulong)ids[g.y * a.k + j] * a.n_embd))[g.x];
        s += wts[g.y * a.k + j] * v;
    }
    ((device float4 *)(y + (ulong)g.y * a.n_embd))[g.x] = s;
}

// Mamba-2 scan over T tokens. Per head h: sp = softplus(dt), decay = exp(sp * A);
// per dim d: S = S * decay + B * x * sp, y = <S, C> + x * D. One simdgroup
// carries 8 dims of a head through the tile, 4 of the 128 states per lane.
struct gx_mamba_args { uint hd, heads_per_group, T, xs, dts, ys, b_off, c_off; };
kernel void gx_mamba2(device float4 *state [[buffer(0)]], device const float *x [[buffer(1)]], device const float *dt [[buffer(2)]],
                      device const float *dtb [[buffer(3)]], device const float *A [[buffer(4)]], device const float *D [[buffer(5)]],
                      device float *y [[buffer(6)]], constant gx_mamba_args &a [[buffer(7)]],
                      uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint d0 = tg * 8, h = d0 / a.hd, g = h / a.heads_per_group;
    const float Ah = A[h], Dh = D[h], db = dtb[h];
    float4 S[8];
    GX_UNROLL for (uint j = 0; j < 8; j++) S[j] = state[(d0 + j) * 32 + lane];
    GX_LOOP for (uint t = 0; t < a.T; t++) {
        device const float *xr = x + (ulong)t * a.xs;
        const float q = dt[(ulong)t * a.dts + h] + db;
        const float sp = q > 20.0f ? q : fast::log2(1.0f + fast::exp2(q * 1.44269504f)) * 0.693147181f, da = fast::exp2(sp * Ah * 1.44269504f);   // the GPU's own instructions: exp and log are long
        const float4 b = ((device const float4 *)(xr + a.b_off + g * 128))[lane] * sp, c = ((device const float4 *)(xr + a.c_off + g * 128))[lane];
        const float4 x0 = ((device const float4 *)(xr + d0))[0], x1 = ((device const float4 *)(xr + d0))[1];
        float p[8];
        GX_UNROLL for (uint j = 0; j < 8; j++) {
            S[j] = fma(S[j], float4(da), b * (j < 4 ? x0[j & 3] : x1[j & 3]));
            p[j] = fma(S[j].w, c.w, fma(S[j].z, c.z, fma(S[j].y, c.y, S[j].x * c.x)));
        }
        GX_UNROLL for (uint w = 4; w > 0; w /= 2) {   // the 8 sums over the lanes, one a lane at the end
            const bool up = lane & w;
            GX_UNROLL for (uint i = 0; i < w; i++) { const float lo = p[i], hi = p[i + w]; p[i] = (up ? hi : lo) + simd_shuffle_xor(up ? lo : hi, w); }
        }
        p[0] += simd_shuffle_xor(p[0], 8); p[0] += simd_shuffle_xor(p[0], 16);
        if (lane < 8) y[(ulong)t * a.ys + d0 + lane] = fma(xr[d0 + lane], Dh, p[0]);
    }
    GX_UNROLL for (uint j = 0; j < 8; j++) state[(d0 + j) * 32 + lane] = S[j];
}

// y += sigmoid(<w, x>) * e: a shared expert's output with its own gate
struct gx_shgate_args { uint n; };
kernel void gx_shgate(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]], device const float *e [[buffer(2)]],
                      device float *y [[buffer(3)]], constant gx_shgate_args &a [[buffer(4)]], constant uint &xs [[buffer(5)]],
                      uint t [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const ulong o = (ulong)t * a.n;
    device const float4 *xr = (device const float4 *)(x + (ulong)t * xs), *wr = (device const float4 *)w, *er = (device const float4 *)(e + o);
    device float4 *yr = (device float4 *)(y + o);
    float s = 0.0f;
    for (uint i = lane; i < a.n / 4; i += 32) s += dot(xr[i], wr[i]);
    s = 1.0f / (1.0f + exp(-simd_sum(s)));
    for (uint i = lane; i < a.n / 4; i += 32) yr[i] += er[i] * s;
}

// ---- Dory 2: a looped block with loop conditioning ----------------------------
// flags: 1 x += f, 2 with f scaled by gate, 4 y = x / rms(x) * w, 8 plus b
struct gx_cnorm_args { uint n, ys, flags; float eps; };
kernel void gx_cnorm(device float *x [[buffer(0)]], device const float *f [[buffer(1)]], device const float *gate [[buffer(2)]],
                     device const float *w [[buffer(3)]], device const float *b [[buffer(4)]], device float *y [[buffer(5)]],
                     constant gx_cnorm_args &a [[buffer(6)]], device uint4 *z [[buffer(7), function_constant(GX_PACKED)]],
                     uint t [[threadgroup_position_in_grid]], GX_ROW_ARGS) {
    GX_ROW;
    device float4 *xr = (device float4 *)(x + (ulong)t * a.n);
    device const float4 *fr = (device const float4 *)(f + (ulong)t * a.n);
    device float4 *yr = (device float4 *)(y + (ulong)t * a.ys);
    float s = 0.0f;
    for (uint i = R.tid; i < a.n / 4; i += R.nt) {
        float4 v = xr[i];
        if (a.flags & 1) { v += (a.flags & 2) ? fr[i] * ((device const float4 *)gate)[i] : fr[i]; xr[i] = v; }
        s += dot(v, v);
    }
    if (!(a.flags & 4)) return;
    s = 1.0f / sqrt(gx_total(s, R, part) / float(a.n) + a.eps);
    if (GX_PACKED) { gx_out(xr, (device const float4 *)w, s, yr, z, a.n, t, R); return; }
    for (uint i = R.tid; i < a.n / 4; i += R.nt) {
        const float4 v = xr[i] * s * ((device const float4 *)w)[i];
        yr[i] = (a.flags & 8) ? v + ((device const float4 *)b)[i] : v;
    }
}

// op 0: the input block's output x becomes state and h; the first loop reads their sum
// op 1: a later loop reads norm(state + h) * w + b + h * mix
// op 2: state += sigmoid(u + b) * w * (x - state), and x = state
struct gx_loop_args { uint n, op; float eps; };
kernel void gx_loop(device float4 *x [[buffer(0)]], device float4 *st [[buffer(1)]], device float4 *h [[buffer(2)]],
                    device float4 *in [[buffer(3)]], device const float4 *u [[buffer(4)]], device const float4 *w [[buffer(5)]],
                    device const float4 *b [[buffer(6)]], device const float4 *mix [[buffer(7)]], constant gx_loop_args &a [[buffer(8)]],
                    uint t [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint n = a.n / 4;
    const ulong o = (ulong)t * n;
    float s = 0.0f;
    for (uint i = lane; i < n; i += 32) {
        if (a.op == 0) { const float4 v = x[o + i]; st[o + i] = v; h[o + i] = v; in[o + i] = v + v; x[o + i] = v + v; }
        else if (a.op == 1) { const float4 v = st[o + i] + h[o + i]; in[o + i] = v; s += dot(v, v); }
        else { const float4 v = st[o + i], r = v + w[i] / (1.0f + exp(-(u[o + i] + b[i]))) * (x[o + i] - v); st[o + i] = r; x[o + i] = r; }
    }
    if (a.op != 1) return;
    s = 1.0f / sqrt(simd_sum(s) / float(a.n) + a.eps);
    for (uint i = lane; i < n; i += 32) x[o + i] = in[o + i] * s * w[i] + b[i] + h[o + i] * mix[i];
}

// Gated DeltaProduct: a token decays the state once, then writes m (key, value)
// pairs one after the other and reads with its query. A thread owns the 64
// numbers of one value row; the 32 rows of a head make a group.
// One token of Dory's delta product or of Mamba-2 (no such heads), like gx_gdn_pre and gx_gdn_post. Groups of 128 channels: conv1d_seq + SiLU,
// from channel first on + t_l2norm of heads of 64, two a group.
kernel void gx_gdp_pre(device const float *x [[buffer(0)]], device const float4 *w [[buffer(1)]], device packed_float3 *hist [[buffer(2)]],
                       device float4 *y [[buffer(3)]], constant uint3 &a [[buffer(4)]], device const float4 *bias [[buffer(5)]],   // channels, first, whether a bias goes in before SiLU
                       uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint at = tg * 128 + lane * 4;
    if (at >= a.x) return;
    float4 v = 0.0f;
    GX_UNROLL for (uint q = 0; q < 4; q++) {
        const uint c = at + q;
        const float4 wc = w[c];
        const float3 h = hist[c];
        const float xv = x[c];
        float r = 0.0f;
        r += wc.x * h.x; r += wc.y * h.y; r += wc.z * h.z; r += wc.w * xv;
        hist[c] = float3(h.y, h.z, xv);
        v[q] = r;
    }
    if (a.z) v += bias[at / 4];
    v = v / (1.0f + exp(-v));
    if (at >= a.y) {
        const float d = dot(v, v), s0 = simd_sum(lane < 16 || GXT == 1 ? d : 0.0f), s1 = simd_sum(lane < 16 ? 0.0f : d);   // GXT 1: heads of 128
        v *= 1.0f / sqrt((lane < 16 || GXT == 1 ? s0 : s1) + 1e-6f);
    }
    y[at / 4] = v;
}
// the output times SiLU(z), then the norm of each of the a.n_k parts of n_v floats, in int8. One group a part.
kernel void gx_gdp_post(device const float4 *x [[buffer(0)]], device const float4 *w [[buffer(1)]], device const float4 *g [[buffer(2)]],
                        device uint *z [[buffer(3)]], constant gx_pre_args &a [[buffer(4)]],
                        uint tg [[threadgroup_position_in_grid]], GX_ROW_ARGS) {
    GX_ROW;
    const uint n4 = a.n_v / 4, at = tg * n4;
    float s = 0.0f;
    for (uint i = R.tid; i < n4; i += R.nt) { const float4 u = g[at + i], v = u / (1.0f + exp(-u)) * x[at + i]; s += dot(v, v); }
    s = 1.0f / sqrt(gx_total(s, R, part) / float(a.n_v) + a.eps);
    for (uint i = R.tid; i < n4; i += R.nt) { const float4 u = g[at + i]; gx_i8_lane(z, at + i, u / (1.0f + exp(-u)) * x[at + i] * s * w[at + i]); }
}
struct gx_gdp_args { uint hk, hv, m, T, xs, gs, ys; };   // x: m value blocks, m key blocks, the query
kernel void gx_gdp(device float4 *state [[buffer(0)]], device const float *x [[buffer(1)]], device const float *ab [[buffer(2)]],
                   device const float *dt [[buffer(3)]], device const float *A [[buffer(4)]], device float *y [[buffer(5)]],
                   constant gx_gdp_args &a [[buffer(6)]],
                   uint h [[threadgroup_position_in_grid]], uint row [[thread_index_in_threadgroup]]) {
    const uint vd = a.hv * 32, kd = a.hk * 64, r = h * 32 + row, g = h / (a.hv / a.hk);
    float4 S[16];
    for (uint i = 0; i < 16; i++) S[i] = state[r * 16 + i];
    for (uint t = 0; t < a.T; t++) {
        device const float *xr = x + (ulong)t * a.xs, *gr = ab + (ulong)t * a.gs;   // gates: alpha, then m betas
        const float q = gr[h] + dt[h], sp = q > 20.0f ? q : log(1.0f + exp(q)), da = exp(sp * A[h]);
        for (uint i = 0; i < 16; i++) S[i] *= da;
        for (uint j = 0; j < a.m; j++) {
            device const float4 *k = (device const float4 *)(xr + a.m * vd + j * kd + g * 64);
            float4 K[16];
            float d = 0.0f;
            for (uint i = 0; i < 16; i++) { K[i] = k[i]; d += dot(S[i], K[i]); }
            d = (xr[j * vd + r] - d) / (1.0f + exp(-gr[(1 + j) * a.hv + h]));
            for (uint i = 0; i < 16; i++) S[i] += K[i] * d;
        }
        device const float4 *qr = (device const float4 *)(xr + a.m * (vd + kd) + g * 64);
        float o = 0.0f;
        for (uint i = 0; i < 16; i++) o += dot(S[i], qr[i]);
        y[(ulong)t * a.ys + r] = o * 0.125f;   // 1 / sqrt(64)
    }
    for (uint i = 0; i < 16; i++) state[r * 16 + i] = S[i];
}

// gx_gdp for tiles: 8 value rows a simdgroup, 2 of their 64 columns a lane.
// Four times the groups, and a lane loads 2 numbers of a key instead of 64.
template <uint R> static inline float gx_rowsum(thread float *x, uint lane) {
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
// the gates of a tile in place: alpha -> decay, beta -> sigmoid, once per token and head
kernel void gx_gdp_gates(device float *ab [[buffer(2)]], device const float *dt [[buffer(3)]], device const float *A [[buffer(4)]],
                         constant gx_gdp_args &a [[buffer(6)]], uint2 p [[thread_position_in_grid]]) {
    device float *v = ab + (ulong)p.y * a.gs + p.x;
    if (p.x >= a.hv) { *v = 1.0f / (1.0f + exp(-*v)); return; }
    const float q = *v + dt[p.x], sp = q > 20.0f ? q : log(1.0f + exp(q));
    *v = exp(sp * A[p.x]);
}
#define GX_AHEAD 4u
#define GX_HOUSE (GXT < 4 ? GXT : 4)   // a.m, known at compile time here
kernel void gx_gdp_rows(device float *state [[buffer(0)]], device const float *x [[buffer(1)]], device const float *ab [[buffer(2)]],
                        device float *y [[buffer(5)]],
                        constant gx_gdp_args &a [[buffer(6)]],
                        uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint vd = a.hv * 32, kd = a.hk * 64, h = tg / 4, r0 = tg * 8, g = h / (a.hv / a.hk), mine = r0 + lane % 8;
    device float2 *Sr = (device float2 *)(state + (ulong)r0 * 64) + lane;
    float2 S[8];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 8; i++) S[i] = Sr[i * 32];
    GX_LOOP for (uint t0 = 0; t0 < a.T; t0 += GX_AHEAD) {
        // the inputs of GX_AHEAD tokens at once: one wait for memory, not one per token
        float2 k[GX_AHEAD][5];   // m keys, the query
        float v[GX_AHEAD][4], b[GX_AHEAD][4], da[GX_AHEAD];
        GX_UNROLL for (uint n = 0; n < GX_AHEAD; n++) {
            const uint t = min(t0 + n, a.T - 1);
            device const float *xr = x + (ulong)t * a.xs, *gr = ab + (ulong)t * a.gs;
            da[n] = gr[h];
            GX_UNROLL for (uint j = 0; j < 4; j++) { v[n][j] = j < GX_HOUSE ? xr[j * vd + mine] : 0.0f; b[n][j] = j < GX_HOUSE ? gr[(1 + j) * a.hv + h] : 0.0f; }
            GX_UNROLL for (uint j = 0; j < 5; j++) if (j <= GX_HOUSE) k[n][j] = ((device const float2 *)(xr + a.m * vd + j * kd + g * 64))[lane];
        }
        GX_UNROLL for (uint n = 0; n < GX_AHEAD; n++) if (t0 + n < a.T) {
            GX_UNROLL for (uint i = 0; i < 8; i++) S[i] *= da[n];
            float s[8];
            GX_UNROLL for (uint j = 0; j < 4; j++) if (j < GX_HOUSE) {
                const float2 kj = k[n][j];
                GX_UNROLL for (uint i = 0; i < 8; i++) s[i] = dot(S[i], kj);
                const float d = (v[n][j] - gx_rowsum<8>(s, lane)) * b[n][j];
                GX_UNROLL for (uint i = 0; i < 8; i++) S[i] = fma(float2(simd_broadcast(d, i)), kj, S[i]);
            }
            const float2 qv = k[n][GX_HOUSE];
            GX_UNROLL for (uint i = 0; i < 8; i++) s[i] = dot(S[i], qv);
            const float o = gx_rowsum<8>(s, lane) * 0.125f;
            if (lane < 8) y[(ulong)(t0 + n) * a.ys + mine] = o;
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 8; i++) Sr[i * 32] = S[i];
}

// ---- steps that may be taken back (speculative decoding) -------------------
// The recurrent state stays at the last token known to be right. A step keeps
// its inputs, and the next one first replays the `keep` of them that were
// accepted, writes that state, then runs its own T tokens without writing.
struct gx_redo_args { uint head, n_k, n_v, T, keep, xs, gs, ys; float scale; };   // xs: q | k | v rows, gs: gate rows
// 2D interleaved GDN gates for mix_gdn_step: ba [T][2*n_v] -> g [T][beta(n_v) | decay(n_v)].
kernel void gx_gdn_gates(device const float *ba [[buffer(0)]], device const float *dt [[buffer(1)]],
                         device const float *a  [[buffer(2)]], device float *g [[buffer(3)]],
                         constant uint &n_v [[buffer(4)]], uint2 p [[thread_position_in_grid]]) {
    const uint hh = p.x, t = p.y;
    if (hh >= n_v) return;
    device const float *b = ba + (ulong)t * 2 * n_v;
    device float *o = g + (ulong)t * 2 * n_v;
    o[hh] = 1.0f / (1.0f + exp(-b[hh]));
    const float x = b[n_v + hh] + dt[hh];
    const float sp = x > 20.0f ? x : log(1.0f + exp(x));
    o[n_v + hh] = exp(a[hh] * sp);
}

// Gated DeltaNet, head 128; 4 state rows a simdgroup, 4 columns a lane.
kernel void gx_gdn_redo(device float4 *S [[buffer(0)]], device const float *c [[buffer(1)]], device const float *g [[buffer(2)]],
                        device const float *c0 [[buffer(3)]], device const float *g0 [[buffer(4)]], device float *out [[buffer(5)]],
                        constant gx_redo_args &a [[buffer(6)]], uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint hh = tg / 32, j = (tg % 32) * 4, kh = hh % a.n_k, kd = a.n_k * 128;
    const ulong at = ((ulong)hh * 128 + j) * 32 + lane;
    float4 m[4];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 4; i++) m[i] = S[at + i * 32];
    for (uint t = 0; t < a.keep + a.T; t++) {
        const bool old = t < a.keep;
        const uint row = old ? t : t - a.keep;
        device const float *cr = (old ? c0 : c) + (ulong)row * a.xs, *gr = (old ? g0 : g) + (ulong)row * a.gs + hh;
        const float4 kv = ((device const float4 *)(cr + kd + kh * 128))[lane];
        const float4 vv = *(device const float4 *)(cr + 2 * kd + hh * 128 + j);
        const float bt = gr[0], dcy = gr[a.n_v];
        float p[4];
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; i++) { m[i] *= dcy; p[i] = dot(m[i], kv); }
        float ps = gx_sums<4>(p, lane);
        #pragma clang loop unroll(full)
        for (uint h = 4; h < 32; h *= 2) ps += simd_shuffle_xor(ps, ushort(h));
        const float d0 = (vv[lane & 3u] - ps) * bt;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; i++) m[i] = fma(float4(simd_broadcast(d0, i)), kv, m[i]);
        if (t + 1 == a.keep) {
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4; i++) S[at + i * 32] = m[i];
        }
        if (old) continue;
        const float4 qv = ((device const float4 *)(cr + kh * 128))[lane];
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; i++) p[i] = dot(m[i], qv);
        float os = gx_sums<4>(p, lane);
        #pragma clang loop unroll(full)
        for (uint h = 4; h < 32; h *= 2) os += simd_shuffle_xor(os, ushort(h));
        if (lane < 4) out[(ulong)row * a.ys + hh * 128 + j + lane] = os * a.scale;
    }
}
// Causal convolution of width 4 per channel; hist holds the 3 inputs before the replayed ones.
kernel void gx_conv_redo(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]], device float *hist [[buffer(2)]],
                         device const float *x0 [[buffer(3)]], device float *y [[buffer(4)]], constant gx_redo_args &a [[buffer(5)]],
                         uint c [[thread_position_in_grid]]) {
    if (c >= a.xs) return;
    const float4 wr = *(device const packed_float4 *)(w + (ulong)c * 4);
    device float *hc = hist + (ulong)c * 3;
    float3 h = float3(hc[0], hc[1], hc[2]);
    for (uint t = 0; t < a.keep; t++) h = float3(h.yz, x0[(ulong)t * a.xs + c]);
    if (a.keep > 0) { hc[0] = h.x; hc[1] = h.y; hc[2] = h.z; }
    for (uint t = 0; t < a.T; t++) {
        const float v = x[(ulong)t * a.xs + c];
        y[(ulong)t * a.xs + c] = dot(wr, float4(h, v));
        h = float3(h.yz, v);
    }
}

// ---- Inkling 2 ---------------------------------------------------------------
// Attention over the depth. States of a token: nb rows of b (rms-normed when they
// were stored) and, if cur, the norm of x. y = their softmax mix for query tg.x,
// then with wn its rms norm times w. A simdgroup per query and token.
struct gx_mix_args { uint n, nb, cur, wn, bs, qs, ys; float eps; };
// One pipeline for each number of blocks (GXT = blocks stored * 2 + 1 with x). A thread for each
// four floats: 32 lanes looping over the row waited for memory at every turn, 60 us in all.
constant uint GX_STORED = GXT / 2, GX_MIXED = GXT / 2 + GXT % 2;
kernel void gx_mix(device const float *b [[buffer(0)]], device const float *x [[buffer(1)]], device const float *q [[buffer(2)]],
                   device const float *w [[buffer(3)]], device float *y [[buffer(4)]], constant gx_mix_args &a [[buffer(5)]],
                   uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint2 nt3 [[threads_per_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint sgs [[simdgroups_per_threadgroup]]) {
    threadgroup float part[8 * 32];
    const uint n4 = a.n / 4, nt = nt3.x;
    device const float4 *xr = (device const float4 *)(x + (ulong)tg.y * a.n), *qr = (device const float4 *)(q + tg.x * a.n), *wr = (device const float4 *)(w + tg.x * a.n);
    device const float4 *br = (device const float4 *)(b + (ulong)tg.y * a.n);
    device float4 *yr = (device float4 *)(y + (ulong)tg.x * a.qs + (ulong)tg.y * a.ys);
    float d[8], xs = 0.0f;
    for (uint k = 0; k < GX_MIXED; k++) d[k] = 0.0f;
    for (uint i = tid; i < n4; i += nt) {
        const float4 qv = qr[i];
        for (uint k = 0; k < GX_STORED; k++) d[k] += dot(br[(ulong)k * a.bs / 4 + i], qv);
        if (GXT % 2) { const float4 v = xr[i]; d[GX_STORED] += dot(v, qv); xs += dot(v, v); }
    }
    for (uint k = 0; k < GX_MIXED; k++) { d[k] = simd_sum(d[k]); if (lane == 0) part[k * 32 + sg] = d[k]; }
    if (GXT % 2) { xs = simd_sum(xs); if (lane == 0) part[7 * 32 + sg] = xs; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (GXT % 2) xs = 1.0f / sqrt(simd_sum(lane < sgs ? part[7 * 32 + lane] : 0.0f) / float(a.n) + a.eps);
    float mx = -INFINITY, sum = 0.0f, r = 0.0f;
    for (uint k = 0; k < GX_MIXED; k++) {
        d[k] = simd_sum(lane < sgs ? part[k * 32 + lane] : 0.0f) * (k < GX_STORED ? 1.0f : xs) / sqrt(float(a.n));
        mx = max(mx, d[k]);
    }
    for (uint k = 0; k < GX_MIXED; k++) { d[k] = exp(d[k] - mx); sum += d[k]; }
    for (uint k = 0; k < GX_MIXED; k++) d[k] *= (k < GX_STORED ? 1.0f : xs) / sum;
    for (uint i = tid; i < n4; i += nt) {
        float4 v = 0.0f;
        for (uint k = 0; k < GX_MIXED; k++) v += d[k] * (k < GX_STORED ? br[(ulong)k * a.bs / 4 + i] : xr[i]);
        r += dot(v, v);
        yr[i] = v;
    }
    if (!a.wn) return;
    r = simd_sum(r);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) part[sg] = r;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    r = 1.0f / sqrt(simd_sum(lane < sgs ? part[lane] : 0.0f) / float(a.n) + a.eps);
    for (uint i = tid; i < n4; i += nt) yr[i] = yr[i] * r * wr[i];
}
// y = [rms(x), rms(m)], what a loop controller reads
struct gx_ctl_args { uint n, ys; float eps; };
kernel void gx_ctl_in(device const float *x [[buffer(0)]], device const float *m [[buffer(1)]], device float *y [[buffer(2)]],
                      constant gx_ctl_args &a [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    device const float4 *xr = (device const float4 *)((tg.x ? m : x) + (ulong)tg.y * a.n);
    device float4 *yr = (device float4 *)(y + (ulong)tg.y * a.ys + tg.x * a.n);
    float s = 0.0f;
    for (uint i = lane; i < a.n / 4; i += 32) { const float4 v = xr[i]; s += dot(v, v); }
    s = 1.0f / sqrt(simd_sum(s) / float(a.n) + a.eps);
    for (uint i = lane; i < a.n / 4; i += 32) yr[i] = xr[i] * s;
}
// y = rms norm of (1 - tanh(f)) * x + tanh(g) * m, times w
kernel void gx_ctl_out(device const float *x [[buffer(0)]], device const float *m [[buffer(1)]], device float *y [[buffer(2)]],
                       constant gx_ctl_args &a [[buffer(3)]], device const float *g [[buffer(4)]], device const float *f [[buffer(5)]],
                       device const float *w [[buffer(6)]], uint t [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const ulong o = (ulong)t * a.n;
    device float4 *yr = (device float4 *)(y + (ulong)t * a.ys);
    float s = 0.0f;
    for (uint i = lane; i < a.n / 4; i += 32) {
        const float4 xv = ((device const float4 *)(x + o))[i];
        const float4 v = xv - tanh(((device const float4 *)(f + o))[i]) * xv + tanh(((device const float4 *)(g + o))[i]) * ((device const float4 *)(m + o))[i];
        yr[i] = v; s += dot(v, v);
    }
    s = 1.0f / sqrt(simd_sum(s) / float(a.n) + a.eps);
    for (uint i = lane; i < a.n / 4; i += 32) yr[i] = yr[i] * s * ((device const float4 *)w)[i];
}
// Causal convolution of 4 taps with a residual, a thread per (4 channels, token):
// y = s * (x + taps * window), with heads > 0 also taps given per token and head,
// latest first. hist: the 3 rows before the tile, oldest first.
struct gx_sconv_args { uint n, T, xs, ys, heads, ds; float s; uint add; };
// gx_ctl_in to gx_ctl_out for one token and k controllers at once, matrices in F32.
// Control j: weights at down[j], gain[j], forget[j] (floats), its x at x + xo[j], message at m + j * ms.
struct gx_ctl1_args { uint n, r, down_s, up_s; float eps; uint ms; packed_uint3 xo, down, gain, forget; };
kernel void gx_ctl1_down(device const float *x [[buffer(0)]], device const float *m [[buffer(1)]], device float *y [[buffer(2)]],
                         constant gx_ctl1_args &a [[buffer(3)]], device const float *w [[buffer(4)]],
                         uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    device const float4 *xr = (device const float4 *)(x + a.xo[tg.y]), *mr = (device const float4 *)(m + tg.y * a.ms);
    const uint r0 = tg.x * 4, n4 = a.n / 4;
    device const float *wr = w + a.down[tg.y] + (ulong)r0 * a.down_s;
    float2 q = 0.0f;
    float4 sx = 0.0f, sm = 0.0f;
    for (uint i = lane; i < n4; i += 32) {
        const float4 xv = xr[i], mv = mr[i];
        q += float2(dot(xv, xv), dot(mv, mv));
        for (uint j = 0; j < 4; j++) {
            device const float4 *f = (device const float4 *)(wr + (ulong)j * a.down_s);
            sx[j] += dot(f[i], xv); sm[j] += dot(f[n4 + i], mv);
        }
    }
    q = 1.0f / sqrt(simd_sum(q) / float(a.n) + a.eps);
    const float4 v = simd_sum(sx) * q.x + simd_sum(sm) * q.y;
    if (lane == 0) *(device float4 *)(y + tg.y * a.r + r0) = v;
}
kernel void gx_ctl1_up(device const float *x [[buffer(0)]], device const float *m [[buffer(1)]], device float *y [[buffer(2)]],
                       constant gx_ctl1_args &a [[buffer(3)]], device const float *w [[buffer(4)]], device const float *d [[buffer(5)]],
                       uint2 t [[thread_position_in_grid]]) {
    if (t.x >= a.n) return;
    device const float4 *g = (device const float4 *)(w + a.gain[t.y] + (ulong)t.x * a.up_s), *f = (device const float4 *)(w + a.forget[t.y] + (ulong)t.x * a.up_s);
    device const float4 *dv = (device const float4 *)(d + t.y * a.r);
    float2 s = 0.0f;
    for (uint i = 0; i < a.r / 4; i++) { const float4 v = dv[i]; s += float2(dot(g[i], v), dot(f[i], v)); }
    const float xv = x[a.xo[t.y] + t.x];
    y[t.y * a.n + t.x] = xv - tanh(s.y) * xv + tanh(s.x) * m[t.y * a.ms + t.x];
}
kernel void gx_sconv(device const float *x [[buffer(0)]], device const float4 *w [[buffer(1)]], device float *hist [[buffer(2)]],
                     device float *y [[buffer(3)]], constant gx_sconv_args &a [[buffer(4)]], device const float *dyn [[buffer(5)]],
                     device float *save [[buffer(6)]],
                     uint2 g [[thread_position_in_grid]]) {
    if (g.x * 4 >= a.n || g.y >= a.T) return;
    float4 v[4];
    for (uint i = 0; i < 4; i++) {
        const int p = int(g.y + i) - 3;
        v[i] = p < 0 ? ((device const float4 *)(hist + (p + 3) * a.n))[g.x] : ((device const float4 *)(x + (ulong)p * a.xs))[g.x];
    }
    float4 r = v[3];
    for (uint j = 0; j < 4; j++) r[j] += dot(w[g.x * 4 + j], float4(v[0][j], v[1][j], v[2][j], v[3][j]));
    if (a.heads) {
        const float4 d = ((device const float4 *)(dyn + (ulong)g.y * a.ds))[g.x * 4 / (a.n / a.heads)];
        r += d.x * v[3] + d.y * v[2] + d.z * v[1] + d.w * v[0];
    }
    device float4 *o = (device float4 *)(y + (ulong)g.y * a.ys) + g.x;
    *o = (a.add & 1u) ? *o + r * a.s : r * a.s;
    if (a.add & 2u) ((device float4 *)(save + (ulong)g.y * a.n))[g.x] = v[3];
    else if (a.T == 1) for (uint i = 0; i < 3; i++) ((device float4 *)(hist + i * a.n))[g.x] = v[i + 1];
}
// the last 3 rows of a tile, for the next one
kernel void gx_sconv_keep(device const float *x [[buffer(0)]], device float *hist [[buffer(2)]], constant gx_sconv_args &a [[buffer(4)]],
                          uint g [[thread_position_in_grid]]) {
    if (g * 4 >= a.n) return;
    float4 v[3];
    for (uint i = 0; i < 3; i++) {
        const int p = int(a.T + i) - 3;
        v[i] = p < 0 ? ((device const float4 *)(hist + (p + 3) * a.n))[g] : ((device const float4 *)(x + (ulong)p * a.xs))[g];
    }
    for (uint i = 0; i < 3; i++) ((device float4 *)(hist + i * a.n))[g] = v[i];
}
// Score bias by distance: y[d] = <table[d], r>, r = the 16 values of a token and
// head times w, L2 norm cut to clip. 256 threads a group, 4 distances each.
struct gx_rel_args { uint nh, xs, pos0; float clip, la, lf; };
kernel void gx_rel(device const float *x [[buffer(0)]], device const float4 *w [[buffer(1)]], device const float4 *tab [[buffer(2)]],
                   device half4 *y [[buffer(3)]], constant gx_rel_args &a [[buffer(4)]],
                   uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    device const float4 *xr = (device const float4 *)(x + (ulong)tg.y * a.xs) + tg.x * 4;
    float4 r[4];
    float s = 0.0f;
    for (uint i = 0; i < 4; i++) { r[i] = xr[i] * w[tg.x * 4 + i]; s += dot(r[i], r[i]); }
    s = (s > 0.0f ? min(1.0f, a.clip / sqrt(s)) : 1.0f) * gx_tau(a.pos0 + tg.y, a.la, a.lf);
    float4 o = 0.0f;
    for (uint j = 0; j < 4; j++) for (uint i = 0; i < 4; i++) o[j] += dot(tab[(tid * 4 + j) * 4 + i], r[i]);
    y[((ulong)tg.y * a.nh + tg.x) * (GX_FAR / 4) + tid] = half4(o * s);
}

// ---- Mistral 5 Nano (nemochonk) ------------------------------------------------
// The residual is three streams, ss floats apart. A block reads a weighted sum of them,
// normed; its output u goes back as streams = mix * streams + w * u.
// flags: 1 write u, 2 read by ra into ya, 4 read by rb into yb, 8 all streams = u.
struct gx_hc_args { uint n, ss, ys, flags; float eps; float mix[9], w[3], ra[3], rb[3]; };
kernel void gx_hc(device float *st [[buffer(0)]], device const float *u [[buffer(1)]], device const float *wa [[buffer(2)]], device const float *wb [[buffer(3)]],
                  device float *ya [[buffer(4)]], device float *yb [[buffer(5)]], constant gx_hc_args &a [[buffer(6)]],
                  uint t [[threadgroup_position_in_grid]], GX_ROW_ARGS) {
    GX_ROW;
    device float4 *s0 = (device float4 *)(st + (ulong)t * a.n), *s1 = s0 + a.ss / 4, *s2 = s1 + a.ss / 4;
    device const float4 *ur = (device const float4 *)(u + (ulong)t * a.n);
    device float4 *yar = (device float4 *)(ya + (ulong)t * a.ys), *ybr = (device float4 *)(yb + (ulong)t * a.ys);
    float2 sum = 0.0f;
    for (uint i = R.tid; i < a.n / 4; i += R.nt) {
        float4 v0, v1, v2;
        if (a.flags & 8) v0 = v1 = v2 = ur[i];
        else {
            v0 = s0[i]; v1 = s1[i]; v2 = s2[i];
            if (a.flags & 1) {
                const float4 x0 = v0, x1 = v1, x2 = v2, f = ur[i];
                v0 = a.mix[0] * x0 + a.mix[1] * x1 + a.mix[2] * x2 + a.w[0] * f;
                v1 = a.mix[3] * x0 + a.mix[4] * x1 + a.mix[5] * x2 + a.w[1] * f;
                v2 = a.mix[6] * x0 + a.mix[7] * x1 + a.mix[8] * x2 + a.w[2] * f;
            }
        }
        if (a.flags & 9) { s0[i] = v0; s1[i] = v1; s2[i] = v2; }
        if (a.flags & 2) { const float4 r = a.ra[0] * v0 + a.ra[1] * v1 + a.ra[2] * v2; yar[i] = r; sum.x += dot(r, r); }
        if (a.flags & 4) { const float4 r = a.rb[0] * v0 + a.rb[1] * v1 + a.rb[2] * v2; ybr[i] = r; sum.y += dot(r, r); }
    }
    if (!(a.flags & 6)) return;
    const float2 sc = 1.0f / sqrt(gx_total(sum, R, part) / float(a.n) + a.eps);
    for (uint i = R.tid; i < a.n / 4; i += R.nt) {
        if (a.flags & 2) yar[i] = yar[i] * sc.x * ((device const float4 *)wa)[i];
        if (a.flags & 4) ybr[i] = ybr[i] * sc.y * ((device const float4 *)wb)[i];
    }
}
// gx_gdp_rows with keys of 128 and values of 64: a lane carries 4 of the 128 columns of 8 value rows.
// GXT = writes a token, + 8 for one token. x: m value blocks, m key blocks, the query. After gx_gdp_gates.
constant uint GX_WM = GXT & 7, GX_WA = GXT & 8 ? 1 : 4;
kernel void gx_gdp_wide(device float *state [[buffer(0)]], device const float *x [[buffer(1)]], device const float *ab [[buffer(2)]],
                        device float *y [[buffer(5)]], constant gx_gdp_args &a [[buffer(6)]],
                        uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint vd = a.hv * 64, kd = a.hk * 128, h = tg / 8, r0 = tg * 8, g = h / (a.hv / a.hk), mine = r0 + lane % 8;
    device float4 *Sr = (device float4 *)(state + (ulong)r0 * 128) + lane;
    float4 S[8];
    GX_UNROLL for (uint i = 0; i < 8; i++) S[i] = Sr[i * 32];
    GX_LOOP for (uint t0 = 0; t0 < a.T; t0 += GX_WA) {
        float4 k[4][5];
        float v[4][4], b[4][4], da[4];
        GX_UNROLL for (uint n = 0; n < 4; n++) if (n < GX_WA) {
            const uint t = min(t0 + n, a.T - 1);
            device const float *xr = x + (ulong)t * a.xs, *gr = ab + (ulong)t * a.gs;
            da[n] = gr[h];
            GX_UNROLL for (uint j = 0; j < 4; j++) if (j < GX_WM) { v[n][j] = xr[j * vd + mine]; b[n][j] = gr[(1 + j) * a.hv + h]; }
            GX_UNROLL for (uint j = 0; j < 5; j++) if (j <= GX_WM) k[n][j] = ((device const float4 *)(xr + a.m * vd + j * kd + g * 128))[lane];
        }
        GX_UNROLL for (uint n = 0; n < 4; n++) if (n < GX_WA && t0 + n < a.T) {
            GX_UNROLL for (uint i = 0; i < 8; i++) S[i] *= da[n];
            float s[8];
            GX_UNROLL for (uint j = 0; j < 4; j++) if (j < GX_WM) {
                const float4 kj = k[n][j];
                GX_UNROLL for (uint i = 0; i < 8; i++) s[i] = dot(S[i], kj);
                const float d = (v[n][j] - gx_rowsum<8>(s, lane)) * b[n][j];
                GX_UNROLL for (uint i = 0; i < 8; i++) S[i] = fma(float4(simd_broadcast(d, i)), kj, S[i]);
            }
            const float4 qv = k[n][GX_WM];
            GX_UNROLL for (uint i = 0; i < 8; i++) s[i] = dot(S[i], qv);
            const float o = gx_rowsum<8>(s, lane) * 0.08838834764831845f;   // 1 / sqrt(128)
            if (lane < 8) y[(ulong)(t0 + n) * a.ys + mine] = o;
        }
    }
    GX_UNROLL for (uint i = 0; i < 8; i++) Sr[i * 32] = S[i];
}
// Layer norm: (x - mean) / sqrt(variance + eps) * w + b, the n biases after the n weights
struct gx_lnorm_args { uint n, xs, ys, half_out; float eps; };
kernel void gx_lnorm(device const float *x [[buffer(0)]], device const float4 *w [[buffer(1)]], device float *y [[buffer(2)]],
                     constant gx_lnorm_args &a [[buffer(3)]], uint t [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    device const float4 *xr = (device const float4 *)(x + (ulong)t * a.xs);
    const uint n4 = a.n / 4;
    if (n4 <= 256) {
        float4 reg[8];
        float m = 0.0f;
        GX_UNROLL for (uint k = 0; k < 8; k++) {
            const uint i = k * 32 + lane;
            const float4 rv = i < n4 ? xr[i] : float4(0.0f);
            reg[k] = rv;
            m += dot(rv, float4(1.0f));
        }
        m = simd_sum(m) / float(a.n);
        float v = 0.0f;
        GX_UNROLL for (uint k = 0; k < 8; k++) {
            const uint i = k * 32 + lane;
            if (i < n4) { const float4 d = reg[k] - m; v += dot(d, d); }
        }
        v = 1.0f / sqrt(simd_sum(v) / float(a.n) + a.eps);
        GX_UNROLL for (uint k = 0; k < 8; k++) {
            const uint i = k * 32 + lane;
            if (i < n4) {
                const float4 r = (reg[k] - m) * v * w[i] + w[n4 + i];
                if (a.half_out) ((device half4 *)((device half *)y + (ulong)t * a.ys))[i] = half4(r);
                else ((device float4 *)(y + (ulong)t * a.ys))[i] = r;
            }
        }
        return;
    }
    float m = 0.0f, v = 0.0f;
    for (uint i = lane; i < n4; i += 32) m += dot(xr[i], float4(1.0f));
    m = simd_sum(m) / float(a.n);
    for (uint i = lane; i < n4; i += 32) { const float4 d = xr[i] - m; v += dot(d, d); }
    v = 1.0f / sqrt(simd_sum(v) / float(a.n) + a.eps);
    for (uint i = lane; i < n4; i += 32) {
        const float4 r = (xr[i] - m) * v * w[i] + w[n4 + i];
        if (a.half_out) ((device half4 *)((device half *)y + (ulong)t * a.ys))[i] = half4(r);
        else ((device float4 *)(y + (ulong)t * a.ys))[i] = r;
    }
}
// Which keys a token attends to: the sum over 4 heads of weight * relu(<q, k>), 128 wide,
// for keys 0 .. pos0 + t. 8 tokens and 64 keys a group, a thread for each key.
struct gx_ix_args { uint T, P, pos0, top, qs, wo; float s; };   // P: keys and floats of a row of scores
// The key is read four values at a time on purpose: with all 128 of them in registers the driver's compiler
// made code that loses parts of the products (macOS 26.7.5, Radeon Pro 5600M; the scores were 2 to 23 % wrong).
kernel void gx_ix_score(device const float *q [[buffer(0)]], device const half *k [[buffer(1)]], device const float *w [[buffer(2)]],
                        device float *y [[buffer(3)]], constant gx_ix_args &a [[buffer(4)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float4 qt[1024];   // 8 tokens, 4 heads, 32 x 4 values
    const uint t0 = tg.y * 8, nt = min(8u, a.T - t0), key = tg.x * 64 + tid;
    for (uint i = tid; i < 1024; i += 64) qt[i] = i / 128 < nt ? ((device const float4 *)(q + (ulong)(t0 + i / 128) * a.qs))[i % 128] : float4(0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (key >= a.P) return;
    device const half4 *kr = (device const half4 *)(k + (ulong)key * 128);
    float4 d[8];
    GX_UNROLL for (uint t = 0; t < 8; t++) d[t] = 0.0f;
    for (uint i = 0; i < 32; i++) {
        const float4 kv = float4(kr[i]);
        GX_UNROLL for (uint t = 0; t < 8; t++) {
            threadgroup const float4 *r = qt + t * 128 + i;
            d[t] += float4(dot(r[0], kv), dot(r[32], kv), dot(r[64], kv), dot(r[96], kv));
        }
    }
    for (uint t = 0; t < nt; t++) y[(ulong)(t0 + t) * a.P + key] = dot(max(d[t], 0.0f), *(device const float4 *)(w + (ulong)(t0 + t) * 4)) * a.s;
}
// The top scores of a token, in the order of their positions: the smallest score that still
// belongs to them is found digit by digit. Of keys that tie there the latest are taken.
static inline uint gx_ix_order(float s) { const uint b = as_type<uint>(s + 0.0f); return b >> 31 ? ~b : b | 0x80000000u; }
kernel void gx_ix_select(device const float *s [[buffer(0)]], device uint *out [[buffer(1)]], constant gx_ix_args &a [[buffer(4)]],
                         uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]], uint warp [[simdgroup_index_in_threadgroup]]) {
    threadgroup atomic_uint hist[2048];
    threadgroup uint2 cnt[2048];
    threadgroup uint2 wsum[8];
    threadgroup uint bsum[256];
    threadgroup uint bwsum[8];
    threadgroup uint at[3];   // the digits so far, how many are still wanted, how many tie
    const uint n = a.pos0 + t + 1;
    device uint *o = out + (ulong)t * a.top;
    if (n <= a.top) { for (uint i = tid; i < n; i += 256) o[i] = i; return; }
    device const float *sr = s + (ulong)t * a.P;
    if (tid == 0) { at[0] = 0; at[1] = a.top; at[2] = 0; }
    GX_LOOP for (uint pass = 0; pass < 3; pass++) {
        const uint sh = pass == 0 ? 21 : pass == 1 ? 10 : 0, bits = pass == 2 ? 10 : 11, bins = 1u << bits;
        for (uint i = tid; i < 2048; i += 256) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint high = at[0];
        for (uint i = tid; i < n; i += 256) {
            const uint k = gx_ix_order(sr[i]);
            if (pass == 0 || k >> (sh + bits) == high) atomic_fetch_add_explicit(&hist[(k >> sh) & (bins - 1)], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Parallel descending reduction over 2048 bins (8 bins per thread, 8 warps) instead of serial 2048-bin scan.
        const uint per = bins / 256;
        uint s8 = 0;
        for (uint j = 0; j < per; j++) s8 += atomic_load_explicit(&hist[bins - 1 - (tid * per + j)], memory_order_relaxed);
        const uint wtot = simd_sum(s8);
        if (lane == 0) bwsum[warp] = wtot;
        bsum[tid] = simd_prefix_exclusive_sum(s8);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            uint want = at[1], wi = 0;
            while (wi < 7 && bwsum[wi] < want) { want -= bwsum[wi]; wi++; }
            uint ti = wi * 32;
            uint prev = 0;
            for (uint l = 0; l < 32; l++) {
                const uint next = (l + 1 < 32) ? bsum[wi * 32 + l + 1] : bwsum[wi];
                if (next >= want || l == 31) { ti = wi * 32 + l; prev = bsum[ti]; break; }
            }
            want -= prev;
            uint b = bins - 1 - ti * per;
            uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
            while (c < want && b > 0) { want -= c; b--; c = atomic_load_explicit(&hist[b], memory_order_relaxed); }
            at[0] = (high << bits) | b; at[1] = want; at[2] = c;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint edge = at[0], skip = at[2] - at[1], part = (n + 2047) / 2048;   // skip: the first of those that tie
    for (uint c = tid; c < 2048; c += 256) {
        uint2 m = 0;
        for (uint i = c * part; i < min(n, (c + 1) * part); i++) { const uint k = gx_ix_order(sr[i]); m += uint2(k > edge, k == edge); }
        cnt[c] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Parallel 2-level exclusive prefix sum over cnt[0..2047] (8 entries per thread across 8 warps).
    uint2 local_sum = 0;
    const uint base8 = tid * 8;
    for (uint j = 0; j < 8; j++) local_sum += cnt[base8 + j];
    const uint2 warp_ex = uint2(simd_prefix_exclusive_sum(local_sum.x), simd_prefix_exclusive_sum(local_sum.y));
    const uint2 warp_tot = uint2(simd_sum(local_sum.x), simd_sum(local_sum.y));
    if (lane == 0) wsum[warp] = warp_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint2 block_off = warp_ex;
    for (uint wi = 0; wi < warp; wi++) block_off += wsum[wi];
    for (uint j = 0; j < 8; j++) {
        const uint2 v = cnt[base8 + j];
        cnt[base8 + j] = block_off;
        block_off += v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint c = tid; c < 2048; c += 256) {
        uint2 m = cnt[c];
        for (uint i = c * part; i < min(n, (c + 1) * part); i++) {
            const uint k = gx_ix_order(sr[i]);
            if (k > edge || (k == edge && m.y >= skip)) o[m.x + (m.y > skip ? m.y - skip : 0)] = i;
            m += uint2(k > edge, k == edge);
        }
    }
}
// Attention over the chosen keys, 16 heads of 256 with one key and value head: scores
// [token][key][head], their softmax, the sums. GXT: the format of the K/V rows, as in gx_pair_*.
struct gx_sel_args { uint T, pos0, top; float scale; };
kernel void gx_sel_dot(device const float *q [[buffer(0)]], device const half *k [[buffer(1)]], device const uint *id [[buffer(2)]], device float4 *y [[buffer(3)]],
                       constant gx_sel_args &a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float4 qt[16][64];
    for (uint i = tid; i < 1024; i += 64) qt[i / 64][i % 64] = ((device const float4 *)(q + (ulong)tg.y * 4096))[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint j = tg.x * 64 + tid;
    if (j >= min(a.top, a.pos0 + tg.y + 1)) return;
    const uint row = id[(ulong)tg.y * a.top + j];
    float4 d[4];
    GX_UNROLL for (uint h = 0; h < 4; h++) d[h] = 0.0f;
    GX_LOOP for (uint i = 0; i < 64; i++) {
        const float4 kv = float4(gx_kv4(k, row, 256, i));
        GX_UNROLL for (uint h = 0; h < 16; h++) d[h / 4][h % 4] += dot(qt[h][i], kv);
    }
    GX_UNROLL for (uint h = 0; h < 4; h++) y[((ulong)tg.y * a.top + j) * 4 + h] = d[h] * a.scale;
}
kernel void gx_sel_soft(device float4 *y [[buffer(3)]], constant gx_sel_args &a [[buffer(4)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    device float4 *r = y + (ulong)tg.y * a.top * 4 + tg.x;   // 4 heads
    const uint n = min(a.top, a.pos0 + tg.y + 1);
    float4 mx = -INFINITY, s = 0.0f;
    for (uint i = lane; i < n; i += 32) mx = max(mx, r[i * 4]);
    mx = simd_max(mx);
    for (uint i = lane; i < n; i += 32) { const float4 e = exp(r[i * 4] - mx); r[i * 4] = e; s += e; }
    s = 1.0f / simd_sum(s);
    for (uint i = lane; i < n; i += 32) r[i * 4] *= s;
}
kernel void gx_sel_sum(device const half *v [[buffer(1)]], device const uint *id [[buffer(2)]], device const float4 *w [[buffer(3)]],
                       constant gx_sel_args &a [[buffer(4)]], device float4 *y [[buffer(5)]],
                       uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint n = min(a.top, a.pos0 + tg.y + 1);   // tg.x: 4 of the 256 columns
    float4 s[16];
    GX_UNROLL for (uint h = 0; h < 16; h++) s[h] = 0.0f;
    GX_LOOP for (uint j = lane; j < n; j += 32) {
        const float4 vv = float4(gx_kv4(v, id[(ulong)tg.y * a.top + j], 256, tg.x));
        device const float4 *wr = w + ((ulong)tg.y * a.top + j) * 4;
        GX_UNROLL for (uint h = 0; h < 16; h++) s[h] += wr[h / 4][h % 4] * vv;
    }
    GX_UNROLL for (uint h = 0; h < 16; h++) { const float4 o = simd_sum(s[h]); if (lane == h) y[(ulong)tg.y * 1024 + h * 64 + tg.x] = o; }
}
