// The picture encoder: a plain vision transformer in fp16 with fp32 sums.
// Rows never lie a power of two apart (DESIGN.md 10k), so every buffer has a stride.
#include <metal_stdlib>
using namespace metal;

constant uint MODE [[function_constant(0)]];   // where a product goes: 0 half, 1 gelu then half, 2 added to float rows, 3 float rows, 4 times what is there (half), 5 gelu with erf then half
constant bool BIAS [[function_constant(1)]];
constant uint PAIRS [[function_constant(2)]];  // numbers of a head that turn together: 0 half a head apart, 1 a quarter, 2 neighbours
constant bool RMS [[function_constant(3)]];    // norms divide by the root of the mean square; so are q, k and v of each head
constant uint OUT [[function_constant(4)]];    // where a norm goes: 0 half, 1 added to float rows, 2 float rows

struct vi_mm { uint n_in, xs, ws, ys, xz, wz, yz, n_out, rows; };   // strides of rows and of heads, in numbers
struct vi_norm { uint n, xs, ys; float eps; };
struct vi_split { uint hd, nh, xs, qs, qz, vs, vz; float scale; };
struct vi_soft { uint n, s, z, pad; };   // pad: patches at the end that do not exist

static float4 gelu(float4 x) { return 0.5f * x * (1 + tanh(clamp(0.7978845608f * (x + 0.044715f * x * x * x), -20.0f, 20.0f))); }

static float4 gelu_erf(float4 x) {   // erf by Abramowitz and Stegun 7.1.26, within 1.5e-7
    const float4 z = min(abs(x) * 0.70710678f, 10.0f), t = 1 / (1 + 0.3275911f * z);
    const float4 e = 1 - t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f)))) * exp(-z * z);
    return 0.5f * x * (1 + select(e, -e, x < 0));
}

// y = x W^T: a group makes 64 x 64 results, a thread 8 x 8. 32 numbers of each row at a time go through
// group memory. The shape matters as in mm_fp (sengine.metal): rows past the end are clamped, a block is
// loaded before it is stored, group rows are 9 half4 apart.
#ifndef VI_HALF
#define VI_HALF 1   // times 4 products are added in fp16 before they go to an fp32 sum; 4 is 1.3 times as fast and half as exact
#endif
#define VI_UN _Pragma("clang loop unroll(full)")
kernel void vi_mul(device const half4 *x [[buffer(0)]], device const half4 *w [[buffer(1)]], device half4 *yh [[buffer(2)]],
                   device float4 *yf [[buffer(3)]], device const float4 *b [[buffer(4)]], constant vi_mm &a [[buffer(5)]],
                   uint3 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half4 ws[64 * 9], xs[64 * 9];
    const uint r0 = g.x * 64, t0 = g.y * 64, tr = (tid & 7) * 8, tt = (tid >> 3) * 8;
    device const half4 *wp = w + g.z * (a.wz / 4) + min(r0 + tid, a.n_out - 1) * (a.ws / 4);
    device const half4 *xp = x + g.z * (a.xz / 4) + min(t0 + tid, a.rows - 1) * (a.xs / 4);
    float4 acc[8][2];
    VI_UN for (uint j = 0; j < 8; j++) VI_UN for (uint i = 0; i < 2; i++) acc[j][i] = 0.0f;
    threadgroup const half4 *wq = ws + tr * 9, *xq = xs + tt * 9;
    const uint n = a.n_in / 32;
    for (uint c = 0; c < n; c++) {
        half4 lw[8], lx[8];
        VI_UN for (uint i = 0; i < 8; i++) lw[i] = wp[c * 8 + i];
        VI_UN for (uint i = 0; i < 8; i++) lx[i] = xp[c * 8 + i];
        VI_UN for (uint i = 0; i < 8; i++) ws[tid * 9 + i] = lw[i];
        VI_UN for (uint i = 0; i < 8; i++) xs[tid * 9 + i] = lx[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        VI_UN for (uint k0 = 0; k0 < 8; k0 += VI_HALF) {
        half2 h[8][4];
        VI_UN for (uint j = 0; j < 8; j++) VI_UN for (uint i = 0; i < 4; i++) h[j][i] = half2(0.0h);
        VI_UN for (uint k = k0; k < k0 + VI_HALF; k++) {
            half4 wv[8], xv[8];
            VI_UN for (uint i = 0; i < 8; i++) wv[i] = wq[i * 9 + k];
            VI_UN for (uint j = 0; j < 8; j++) xv[j] = xq[j * 9 + k];
            VI_UN for (uint d = 0; d < 4; d++) VI_UN for (uint j = 0; j < 8; j++) VI_UN for (uint i = 0; i < 4; i++)
                h[j][i] = fma(half2(wv[2 * i][d], wv[2 * i + 1][d]), half2(xv[j][d]), h[j][i]);
        }
        VI_UN for (uint j = 0; j < 8; j++) VI_UN for (uint i = 0; i < 2; i++) acc[j][i] += float4(float2(h[j][2 * i]), float2(h[j][2 * i + 1]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint rem = a.n_in / 4 - n * 8;
    if (rem > 0) {   // stage all tail elements (1..7) behind a single barrier
        for (uint i = 0; i < rem; i++) {
            ws[tid * 9 + i] = wp[n * 8 + i];
            xs[tid * 9 + i] = xp[n * 8 + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < rem; k++) {
            half4 wv[8], xv[8];
            VI_UN for (uint i = 0; i < 8; i++) wv[i] = wq[i * 9 + k];
            VI_UN for (uint j = 0; j < 8; j++) xv[j] = xq[j * 9 + k];
            VI_UN for (uint j = 0; j < 8; j++) VI_UN for (uint i = 0; i < 2; i++)
                acc[j][i] += float4(xv[j] * half4x4(wv[4 * i], wv[4 * i + 1], wv[4 * i + 2], wv[4 * i + 3]));
        }
    }
    const uint o = g.z * (a.yz / 4) + (t0 + tt) * (a.ys / 4) + (r0 + tr) / 4;
    VI_UN for (uint i = 0; i < 2; i++) if (r0 + tr + 4 * i < a.n_out) {
        const float4 c = BIAS ? b[(r0 + tr) / 4 + i] : 0.0f;
        VI_UN for (uint j = 0; j < 8; j++) if (t0 + tt + j < a.rows) {
            const uint at = o + j * (a.ys / 4) + i;
            float4 r = acc[j][i] + c;
            if (MODE == 1) r = gelu(r);
            if (MODE == 5) r = gelu_erf(r);
            if (MODE == 4) r *= float4(yh[at]);
            if (MODE < 2 || MODE > 3) yh[at] = half4(r); else if (MODE == 2) yf[at] += r; else yf[at] = r;
        }
    }
}

kernel void vi_layernorm(device const float4 *x [[buffer(0)]], device const float4 *w [[buffer(1)]], device const float4 *b [[buffer(2)]],
                         device half4 *y [[buffer(3)]], constant vi_norm &a [[buffer(4)]], device float4 *yf [[buffer(5)]], uint row [[threadgroup_position_in_grid]],
                         uint t [[thread_index_in_threadgroup]], threadgroup float2 *part [[threadgroup(0)]]) {
    device const float4 *X = x + row * (a.xs / 4);
    const uint n = a.n / 4, sg = t >> 5, lane = t & 31;
    const uint o = row * (a.ys / 4);
    if (n <= 512) {
        // Single HBM read: cache up to 8 float4s per thread in registers.
        float4 xv[8];
        uint cnt = 0;
        float m = 0.0f;
        for (uint i = t; i < n; i += 64, cnt++) {
            xv[cnt] = X[i];
            if (!RMS) m += dot(xv[cnt], float4(1.0f));
        }
        if (!RMS) {
            m = simd_sum(m);
            if (lane == 0) part[sg].x = m;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            m = (part[0].x + part[1].x) / (float)a.n;
        }
        float v = 0.0f;
        for (uint k = 0; k < cnt; k++) {
            const float4 d = RMS ? xv[k] : (xv[k] - m);
            v += dot(d, d);
        }
        v = simd_sum(v);
        if (lane == 0) part[sg].y = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float s = rsqrt((part[0].y + part[1].y) / (float)a.n + a.eps);
        for (uint k = 0, i = t; k < cnt; k++, i += 64) {
            const float4 r = RMS ? xv[k] * s * w[i] : (xv[k] - m) * s * w[i] + b[i];
            if (OUT == 0) y[o + i] = half4(r); else if (OUT == 1) yf[o + i] += r; else yf[o + i] = r;
        }
        return;
    }
    float m = 0.0f;
    if (!RMS) {
        for (uint i = t; i < n; i += 64) m += dot(X[i], float4(1.0f));
        m = simd_sum(m);
        if (lane == 0) part[sg].x = m;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        m = (part[0].x + part[1].x) / (float)a.n;
    }
    float v = 0.0f;
    for (uint i = t; i < n; i += 64) { const float4 d = X[i] - m; v += dot(d, d); }
    v = simd_sum(v);
    if (lane == 0) part[sg].y = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float s = rsqrt((part[0].y + part[1].y) / (float)a.n + a.eps);
    for (uint i = t; i < n; i += 64) {
        const float4 r = RMS ? X[i] * s * w[i] : (X[i] - m) * s * w[i] + b[i];
        if (OUT == 0) y[o + i] = half4(r); else if (OUT == 1) yf[o + i] += r; else yf[o + i] = r;
    }
}
kernel void vi_flat(device const float4 *x [[buffer(0)]], device half4 *y [[buffer(1)]], constant vi_norm &a [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
    y[g.y * (a.ys / 4) + g.x] = half4(x[g.y * (a.xs / 4) + g.x]);
}

// rows of q, k, v -> heads: 1 wave (32 lanes) per (head, token) for coalesced loads/stores.
kernel void vi_heads(device const half *x [[buffer(0)]], device const float2 *cs [[buffer(1)]], device half *q [[buffer(2)]],
                     device half *k [[buffer(3)]], device half *v [[buffer(4)]], constant vi_split &a [[buffer(5)]],
                     device const float *qn [[buffer(6)]], device const float *kn [[buffer(7)]],
                     uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    const uint n = a.hd * a.nh, h2 = a.hd / 2;
    device const half *X = x + g.y * a.xs + g.x * a.hd;
    device half *Q = q + g.x * a.qz + g.y * a.qs, *K = k + g.x * a.qz + g.y * a.qs, *V = v + g.x * a.vz + g.y;
    device const float2 *C = cs + g.y * h2;
    float sq = a.scale, sk = 1.0f, sv = 1.0f;
    if (RMS) {
        float3 r = 0.0f;
        for (uint i = lane; i < a.hd; i += 32) { const float3 e = float3(X[i], X[n + i], X[2 * n + i]); r += e * e; }
        r = float3(simd_sum(r.x), simd_sum(r.y), simd_sum(r.z));
        r = rsqrt(r / (float)a.hd + 1e-6f);
        sq *= r.x; sk = r.y; sv = r.z;
    }
    const uint h4 = h2 / 2;
    for (uint i = lane; i < h2; i += 32) {
        const uint f = PAIRS == 0 ? i : PAIRS == 1 ? i + (i < h4 ? 0 : h4) : 2 * i, l = f + (PAIRS == 0 ? h2 : PAIRS == 1 ? h4 : 1);
        float2 c = C[i], u = float2(X[f], X[l]) * sq, p = float2(X[n + f], X[n + l]) * sk;
        if (RMS) { u *= float2(qn[f], qn[l]); p *= float2(kn[f], kn[l]); }
        Q[i] = half(u.x * c.x - u.y * c.y); Q[i + h2] = half(u.y * c.x + u.x * c.y);
        K[i] = half(p.x * c.x - p.y * c.y); K[i + h2] = half(p.y * c.x + p.x * c.y);
    }
    for (uint i = lane; i < a.hd; i += 32) V[i * a.vs] = half(X[2 * n + i] * sv);
}

kernel void vi_softmax(device half4 *x [[buffer(0)]], constant vi_soft &a [[buffer(1)]], uint2 g [[threadgroup_position_in_grid]],
                       uint t [[thread_index_in_threadgroup]], threadgroup float *part [[threadgroup(0)]]) {
    device half4 *X = x + g.y * (a.z / 4) + g.x * (a.s / 4);
    const uint n = a.n / 4, sg = t >> 5, lane = t & 31;
    const bool4 pad_mask = uint4(0, 1, 2, 3) + a.pad >= 4;
    if (n <= 512) {
        // Single HBM read + single exp() pass: cache row in registers.
        half4 hv[8];
        uint cnt = 0;
        half4 m4 = -HALF_MAX;
        for (uint c = t; c < n; c += 64, cnt++) {
            half4 v = X[c];
            if (a.pad > 0 && c == n - 1) v = select(v, half4(-HALF_MAX), pad_mask);
            hv[cnt] = v;
            m4 = max(m4, v);
        }
        float m = simd_max(max(max((float)m4.x, (float)m4.y), max((float)m4.z, (float)m4.w)));
        if (lane == 0) part[sg] = m;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        m = max(part[0], part[1]);
        float4 ev[8];
        float s = 0.0f;
        for (uint k = 0; k < cnt; k++) {
            ev[k] = exp(float4(hv[k]) - m);
            s += dot(ev[k], float4(1.0f));
        }
        s = simd_sum(s);
        if (lane == 0) part[sg] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = 1.0f / (part[0] + part[1]);
        for (uint k = 0, c = t; k < cnt; k++, c += 64) {
            X[c] = half4(ev[k] * inv);
        }
        return;
    }
    half4 m4 = -HALF_MAX;
    for (uint c = t; c < n; c += 512) {
        half4 v[8];
        VI_UN for (uint i = 0; i < 8; i++) {
            const uint idx = min(c + i * 64, n - 1);
            v[i] = X[idx];
            if (a.pad > 0 && idx == n - 1) v[i] = select(v[i], half4(-HALF_MAX), pad_mask);
        }
        VI_UN for (uint i = 0; i < 8; i++) m4 = max(m4, v[i]);
    }
    float m = simd_max(max(max((float)m4.x, (float)m4.y), max((float)m4.z, (float)m4.w)));
    if (lane == 0) part[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m = max(part[0], part[1]);
    float s = 0.0f;
    for (uint c = t; c < n; c += 512) {
        half4 v[8];
        VI_UN for (uint i = 0; i < 8; i++) {
            const uint idx = min(c + i * 64, n - 1);
            v[i] = X[idx];
            if (a.pad > 0 && idx == n - 1) v[i] = select(v[i], half4(-HALF_MAX), pad_mask);
        }
        VI_UN for (uint i = 0; i < 8; i++) if (c + i * 64 < n) s += dot(exp(float4(v[i]) - m), float4(1.0f));
    }
    s = simd_sum(s);
    if (lane == 0) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = 1.0f / (part[0] + part[1]);
    for (uint c = t; c < n; c += 512) {
        half4 v[8];
        VI_UN for (uint i = 0; i < 8; i++) {
            const uint idx = min(c + i * 64, n - 1);
            v[i] = X[idx];
            if (a.pad > 0 && idx == n - 1) v[i] = select(v[i], half4(-HALF_MAX), pad_mask);
        }
        VI_UN for (uint i = 0; i < 8; i++) if (c + i * 64 < n) X[c + i * 64] = half4(exp(float4(v[i]) - m) * inv);
    }
}
