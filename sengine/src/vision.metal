// The picture encoder: a plain vision transformer in fp16 with fp32 sums.
// Rows never lie a power of two apart (DESIGN.md 10k), so every buffer has a stride.
#include <metal_stdlib>
using namespace metal;

constant uint MODE [[function_constant(0)]];   // where a product goes: 0 half, 1 gelu then half, 2 added to float rows, 3 float rows
constant bool BIAS [[function_constant(1)]];

struct vi_mm { uint n_in, xs, ws, ys, xz, wz, yz; };   // strides of rows and of heads, in numbers
struct vi_norm { uint n, xs, ys; float eps; };
struct vi_split { uint hd, nh, xs, qs, qz, vs, vz; float scale; };
struct vi_soft { uint n, s, z; };

static float4 gelu(float4 x) { return 0.5f * x * (1 + tanh(clamp(0.7978845608f * (x + 0.044715f * x * x * x), -20.0f, 20.0f))); }

// y = x W^T: a thread makes 4 x 4 results, a group of 8 x 8 threads 32 x 32
kernel void vi_mul(device const half4 *x [[buffer(0)]], device const half4 *w [[buffer(1)]], device half4 *yh [[buffer(2)]],
                   device float4 *yf [[buffer(3)]], device const float4 *b [[buffer(4)]], constant vi_mm &a [[buffer(5)]],
                   uint3 g [[thread_position_in_grid]]) {
    const uint xs = a.xs / 4, ws = a.ws / 4;
    device const half4 *X = x + g.z * (a.xz / 4) + g.y * 4 * xs, *W = w + g.z * (a.wz / 4) + g.x * 4 * ws;
    float4 s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    const uint n = a.n_in / 4;
    for (uint i = 0; i < n;) {
        half4 h0 = 0, h1 = 0, h2 = 0, h3 = 0;
        for (const uint e = min(n, i + 8); i < e; i++) {
            const half4x4 m = half4x4(W[i], W[i + ws], W[i + 2 * ws], W[i + 3 * ws]);
            h0 += X[i] * m; h1 += X[i + xs] * m; h2 += X[i + 2 * xs] * m; h3 += X[i + 3 * xs] * m;
        }
        s0 += float4(h0); s1 += float4(h1); s2 += float4(h2); s3 += float4(h3);
    }
    if (BIAS) { const float4 c = b[g.x]; s0 += c; s1 += c; s2 += c; s3 += c; }
    if (MODE == 1) { s0 = gelu(s0); s1 = gelu(s1); s2 = gelu(s2); s3 = gelu(s3); }
    const uint ys = a.ys / 4, o = g.z * (a.yz / 4) + g.y * 4 * ys + g.x;
    if (MODE < 2) { yh[o] = half4(s0); yh[o + ys] = half4(s1); yh[o + 2 * ys] = half4(s2); yh[o + 3 * ys] = half4(s3); }
    else if (MODE == 2) { yf[o] += s0; yf[o + ys] += s1; yf[o + 2 * ys] += s2; yf[o + 3 * ys] += s3; }
    else { yf[o] = s0; yf[o + ys] = s1; yf[o + 2 * ys] = s2; yf[o + 3 * ys] = s3; }
}

kernel void vi_layernorm(device const float4 *x [[buffer(0)]], device const float4 *w [[buffer(1)]], device const float4 *b [[buffer(2)]],
                         device half4 *y [[buffer(3)]], constant vi_norm &a [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                         uint t [[thread_index_in_threadgroup]], threadgroup float2 *part [[threadgroup(0)]]) {
    device const float4 *X = x + row * (a.xs / 4);
    const uint n = a.n / 4;
    float m = 0;
    for (uint i = t; i < n; i += 64) m += dot(X[i], float4(1));
    part[t].x = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m = 0;
    for (uint i = 0; i < 64; i++) m += part[i].x;
    m /= a.n;
    float v = 0;
    for (uint i = t; i < n; i += 64) { const float4 d = X[i] - m; v += dot(d, d); }
    part[t].y = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v = 0;
    for (uint i = 0; i < 64; i++) v += part[i].y;
    const float s = 1 / sqrt(v / a.n + a.eps);
    device half4 *Y = y + row * (a.ys / 4);
    for (uint i = t; i < n; i += 64) Y[i] = half4((X[i] - m) * s * w[i] + b[i]);
}

// rows of q, k, v -> heads: q and k turned by the patch's place, v with one row per dimension
kernel void vi_heads(device const half *x [[buffer(0)]], device const float2 *cs [[buffer(1)]], device half *q [[buffer(2)]],
                     device half *k [[buffer(3)]], device half *v [[buffer(4)]], constant vi_split &a [[buffer(5)]],
                     uint2 g [[thread_position_in_grid]]) {
    const uint n = a.hd * a.nh, h2 = a.hd / 2;
    device const half *X = x + g.y * a.xs + g.x * a.hd;
    device half *Q = q + g.x * a.qz + g.y * a.qs, *K = k + g.x * a.qz + g.y * a.qs, *V = v + g.x * a.vz + g.y;
    device const float2 *C = cs + g.y * h2;
    for (uint i = 0; i < h2; i++) {
        const float2 c = C[i], u = float2(X[i], X[i + h2]) * a.scale, p = float2(X[n + i], X[n + i + h2]);
        Q[i] = half(u.x * c.x - u.y * c.y); Q[i + h2] = half(u.y * c.x + u.x * c.y);
        K[i] = half(p.x * c.x - p.y * c.y); K[i + h2] = half(p.y * c.x + p.x * c.y);
    }
    for (uint i = 0; i < a.hd; i++) V[i * a.vs] = X[2 * n + i];
}

kernel void vi_softmax(device half4 *x [[buffer(0)]], constant vi_soft &a [[buffer(1)]], uint2 g [[threadgroup_position_in_grid]],
                       uint t [[thread_index_in_threadgroup]], threadgroup float *part [[threadgroup(0)]]) {
    device half4 *X = x + g.y * (a.z / 4) + g.x * (a.s / 4);
    const uint n = a.n / 4;
    half4 m4 = -HALF_MAX;
    for (uint i = t; i < n; i += 64) m4 = max(m4, X[i]);
    part[t] = max(max(m4.x, m4.y), max(m4.z, m4.w));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m = part[0];
    for (uint i = 1; i < 64; i++) m = max(m, part[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = 0;
    for (uint i = t; i < n; i += 64) s += dot(exp(float4(X[i]) - m), float4(1));
    part[t] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s = 0;
    for (uint i = 0; i < 64; i++) s += part[i];
    for (uint i = t; i < n; i += 64) X[i] = half4(exp(float4(X[i]) - m) / s);
}
