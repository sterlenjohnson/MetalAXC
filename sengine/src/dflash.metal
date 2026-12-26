
// ---- DFlash 2 drafter (dflash.m), compiled together with genx.metal --------
// Rows of a block (up to 8 tokens) go through a layer at once. Inputs of a
// matvec are kept side by side in fp16: p[group of 4 tokens][col / 4][token].
#define DF_UNROLL _Pragma("clang loop unroll(full)")
static inline device half4 *df_slot(device half4 *p, uint n, uint t, uint i) {
    return p + (ulong)(t / 4) * n + i * 4 + t % 4;   // (n / 4) columns * 4 tokens = n half4 a group
}

// y = W x for 4 tokens a group: 12 rows a simdgroup, a weight is unpacked once.
// Sums are fp32 (fp16 sums lost a position of LFM2.5 in genx).
// C < 4 computes the first C tokens of a group only.
template <uint R, uint C>
static inline void df_mv_t(device const uchar *wt, device const half4 *x, device float *y, constant gx_mat &w, uint2 tg, uint lane) {
    const uint r0 = tg.x * R, t0 = tg.y * 4;
    float acc[R][C];
    DF_UNROLL for (uint r = 0; r < R; r++) DF_UNROLL for (uint j = 0; j < C; j++) acc[r][j] = 0.0f;
    device const half4 *xg = x + (ulong)tg.y * w.n_in;
    for (uint h = lane; h < w.n_in / 16; h += 32) {
        half4 v[R][4];
        DF_UNROLL for (uint r = 0; r < R; r++) {
            float4 f[4];
            gx_w16(wt + (ulong)min(r0 + r, w.n_out - 1) * w.row_bytes, h, w, f);
            DF_UNROLL for (uint i = 0; i < 4; i++) v[r][i] = half4(f[i]);
        }
        DF_UNROLL for (uint i = 0; i < 4; i++) {
            device const half4 *xp = xg + (h * 4 + i) * 4;
            DF_UNROLL for (uint j = 0; j < C; j++) {
                const half4 xv = xp[j];
                DF_UNROLL for (uint r = 0; r < R; r++) DF_UNROLL for (uint k = 0; k < 4; k++)
                    acc[r][j] = fma(float(v[r][i][k]), float(xv[k]), acc[r][j]);
            }
        }
    }
    DF_UNROLL for (uint r = 0; r < R; r++) DF_UNROLL for (uint j = 0; j < C; j++) {
        const float v = simd_sum(acc[r][j]);
        if (lane == 0 && r0 + r < w.n_out && t0 + j < w.T) y[(ulong)(t0 + j) * w.ys + r0 + r] = v;
    }
}
#define DF_MV(NAME, C) \
kernel void NAME(device const uchar *wt [[buffer(0)]], device const half4 *x [[buffer(1)]], \
                 device float *y [[buffer(2)]], constant gx_mat &w [[buffer(3)]], \
                 uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) { \
    df_mv_t<12, C>(wt, x, y, w, tg, lane); \
}
DF_MV(df_mv, 4)
DF_MV(df_mv1, 1)
DF_MV(df_mv3, 3)

// n, T: row length and rows. kv/hd: heads per row and head width. pos0: position of row 0.
struct df_args { uint n, T, xs, ys, nh, nkv, W, pos0, nctx, side, add, half_out; float eps, freq; };

// y = x / rms(x) * w, plain (ys > 0) and packed
kernel void df_rms(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],
                   device float *y [[buffer(2)]], device half4 *p [[buffer(3)]], constant df_args &a [[buffer(4)]],
                   uint t [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    device const float4 *xr = (device const float4 *)(x + (ulong)t * a.xs), *wr = (device const float4 *)w;
    device float4 *yr = (device float4 *)(y + (ulong)t * a.ys);
    float s = 0.0f;
    for (uint i = lane; i < a.n / 4; i += 32) s += dot(xr[i], xr[i]);
    s = 1.0f / sqrt(simd_sum(s) / float(a.n) + a.eps);
    for (uint i = lane; i < a.n / 4; i += 32) {
        const float4 v = xr[i] * s * wr[i];
        if (a.ys > 0) yr[i] = v;
        *df_slot(p, a.n, t, i) = half4(v);
    }
}

// pack rows; with side set: silu(x) * u
kernel void df_pack(device const float *x [[buffer(0)]], device const float *u [[buffer(1)]],
                    device half4 *p [[buffer(2)]], constant df_args &a [[buffer(3)]], uint2 g [[thread_position_in_grid]]) {
    float4 v = *(device const float4 *)(x + (ulong)g.y * a.xs + g.x * 4);
    if (a.side) v = v / (1.0f + exp(-v)) * *(device const float4 *)(u + (ulong)g.y * a.xs + g.x * 4);
    *df_slot(p, a.n, g.y, g.x) = half4(v);
}

// Dynamic convolution over the block, 2 taps, one coefficient per 16 columns:
// y[t] = (d[t][0] + b[0]) x[t] + (d[t][1] + b[1]) x[t - 1]. Side 0 packs its
// output, side 1 adds it to the residual h. add: x itself.
kernel void df_conv(device const float *x [[buffer(0)]], device const float *d [[buffer(1)]],
                    device const float *b [[buffer(2)]], device half4 *p [[buffer(3)]], device float *h [[buffer(4)]],
                    constant df_args &a [[buffer(5)]], uint2 g [[thread_position_in_grid]]) {
    const uint G = a.n / 16, i = g.x * 4;
    device const float *dr = d + (ulong)g.y * (4 * G) + a.side * 2 * G + g.x / 4;
    device const float4 *br = (device const float4 *)(b + a.side * 2 * a.n + i);
    device const float4 *xr = (device const float4 *)(x + (ulong)g.y * a.xs + i);
    if (a.add) { *(device float4 *)(h + (ulong)g.y * a.n + i) += *xr; return; }   // DFlash: no convolution
    float4 v = (dr[0] + br[0]) * *xr;
    if (g.y > 0) v += (dr[G] + br[a.n / 4]) * *(device const float4 *)(x + (ulong)(g.y - 1) * a.xs + i);
    if (a.side == 0) *df_slot(p, a.n, g.y, g.x) = half4(v);
    else *(device float4 *)(h + (ulong)g.y * a.n + i) += v;
}

// Per head (128 wide): rms norm with weight, rotary embedding over the halves.
// half_out: fp16 rows of the K ring, at a.ys + t (block) or pos % W (context).
// add = 1: no norm and no rope, only the copy (V).
kernel void df_qk(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],
                  device float *y [[buffer(2)]], constant df_args &a [[buffer(3)]], constant float4 *f [[buffer(4)]],
                  uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint pos = a.pos0 + tg.y;
    device const float4 *xr = (device const float4 *)(x + (ulong)tg.y * a.xs + tg.x * 128);
    const ulong row = a.half_out ? (a.ys ? a.ys + tg.y : pos % a.W) : tg.y;
    const ulong at = row * a.nh * 32 + tg.x * 32;   // in vectors of 4
    float4 v = xr[lane];
    if (!a.add) {
        const float s = 1.0f / sqrt(simd_sum(dot(v, v)) / 128.0f + a.eps);
        v *= s * ((device const float4 *)w)[lane];
        const float4 o = simd_shuffle_xor(v, 16);
        const uint l = lane & 15;
        const float4 th = float(pos) * exp2(-log2(a.freq) * (float4(0, 1, 2, 3) + float(l * 4)) / 64.0f) * f[l];
        const float4 c = cos(th) * f[16].x, sn = sin(th) * f[16].x;
        v = lane < 16 ? v * c - o * sn : o * sn + v * c;
    }
    if (a.half_out) ((device half4 *)y)[at + lane] = half4(v);
    else ((device float4 *)y)[at + lane] = v;
}

// Block rows against the context ring (W rows) and the block's own K/V (rows
// W ..), causal unless a.add, window W, one lane per 4 dims. A head's keys are dealt out to
// a.side simdgroups (segments); each keeps its softmax as a running maximum, so
// no score is stored, and df_merge combines them. x4 tokens a vector, G4 vectors.
// Rows go in groups of G4 * 4. A segment in part: T * 32 vectors of values, then G4 maxima and G4 sums.
template <uint G4>
static inline void df_attn_t(device const float *q, device const half4 *k, device const half4 *v, device float4 *part,
                             constant df_args &a, uint hq, uint seg, uint grp, uint lane) {
    constexpr uint T = G4 * 4;
    const uint t0 = grp * T, hk = hq / (a.nh / a.nkv);
    const float scale = 1.0f / sqrt(128.0f);
    float4 qv[T], acc[T], mx[G4], sm[G4];
    DF_UNROLL for (uint t = 0; t < T; t++) {
        qv[t] = ((device const float4 *)(q + (ulong)min(t0 + t, a.T - 1) * a.n + hq * 128))[lane] * scale;
        acc[t] = 0.0f;
    }
    DF_UNROLL for (uint g = 0; g < G4; g++) { mx[g] = -INFINITY; sm[g] = 0.0f; }
    const uint nk = a.nctx + a.T;
    for (uint j = seg; j < nk; j += a.side) {
        const bool blk = j >= a.nctx;
        const uint row = blk ? a.W + j - a.nctx : (a.pos0 - 1 - j) % a.W;   // j: distance - 1 for the context
        const ulong at = ((ulong)row * a.nkv + hk) * 32 + lane;
        const float4 kv = float4(k[at]), vv = float4(v[at]);
        DF_UNROLL for (uint g = 0; g < G4; g++) {
            float4 s;
            DF_UNROLL for (uint i = 0; i < 4; i++) s[i] = dot(qv[g * 4 + i], kv);
            s = simd_sum(s);
            const uint4 t = t0 + g * 4 + uint4(0, 1, 2, 3);
            const bool4 ok = blk ? bool4(a.add) || t >= uint4(j - a.nctx) : j + 1 + t < uint4(a.W);
            s = select(float4(-INFINITY), s, ok);
            const float4 m = max(mx[g], s);
            const float4 keep = select(float4(0.0f), exp(mx[g] - m), mx[g] > -INFINITY);
            const float4 e = select(float4(0.0f), exp(s - m), ok);
            mx[g] = m;
            sm[g] = sm[g] * keep + e;
            DF_UNROLL for (uint i = 0; i < 4; i++) acc[g * 4 + i] = acc[g * 4 + i] * keep[i] + e[i] * vv;
        }
    }
    device float4 *o = part + ((grp * a.nh + hq) * a.side + seg) * (T * 32 + 2 * G4);
    DF_UNROLL for (uint t = 0; t < T; t++) o[t * 32 + lane] = acc[t];
    if (lane == 0) DF_UNROLL for (uint g = 0; g < G4; g++) { o[T * 32 + g] = mx[g]; o[T * 32 + G4 + g] = sm[g]; }
}
template <uint G4>
static inline void df_merge_t(device const float4 *part, device half4 *p, constant df_args &a, uint hq, uint grp, uint lane) {
    constexpr uint T = G4 * 4, N = T * 32 + 2 * G4;
    device const float4 *h = part + (grp * a.nh + hq) * a.side * N;
    float4 m[G4], z[G4], o[T];
    DF_UNROLL for (uint g = 0; g < G4; g++) { m[g] = -INFINITY; z[g] = 0.0f; }
    DF_UNROLL for (uint t = 0; t < T; t++) o[t] = 0.0f;
    for (uint s = 0; s < a.side; s++) DF_UNROLL for (uint g = 0; g < G4; g++) m[g] = max(m[g], h[s * N + T * 32 + g]);
    for (uint s = 0; s < a.side; s++) DF_UNROLL for (uint g = 0; g < G4; g++) {
        const float4 ml = h[s * N + T * 32 + g];
        const float4 f = select(float4(0.0f), exp(ml - m[g]), ml > -INFINITY);
        z[g] += f * h[s * N + T * 32 + G4 + g];
        DF_UNROLL for (uint i = 0; i < 4; i++) o[g * 4 + i] += f[i] * h[s * N + (g * 4 + i) * 32 + lane];
    }
    DF_UNROLL for (uint t = 0; t < T; t++) if (grp * T + t < a.T) *df_slot(p, a.n, grp * T + t, hq * 32 + lane) = half4(o[t] / z[t / 4][t % 4]);
}
#define DF_ATTN(NAME, MERGE, G4) \
kernel void NAME(device const float *q [[buffer(0)]], device const half4 *k [[buffer(1)]], device const half4 *v [[buffer(2)]], \
                 device float4 *part [[buffer(3)]], constant df_args &a [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], \
                 uint lane [[thread_index_in_simdgroup]]) { \
    df_attn_t<G4>(q, k, v, part, a, tg.x, tg.y, tg.z, lane); \
} \
kernel void MERGE(device const float4 *part [[buffer(0)]], device half4 *p [[buffer(1)]], constant df_args &a [[buffer(2)]], \
                  uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) { \
    df_merge_t<G4>(part, p, a, tg.x, tg.y, lane); \
}
DF_ATTN(df_attn4, df_merge4, 1)
DF_ATTN(df_attn8, df_merge8, 2)

// Per row: the 16 largest of every 2048 logits, for the host to merge.
struct df_top_args { uint n_vocab, stride; };
struct df_cand { float v; uint id; };
kernel void df_top(device const float *l [[buffer(0)]], device df_cand *o [[buffer(1)]], constant df_top_args &a [[buffer(2)]],
                   uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint nb = (a.n_vocab + 2047) / 2048, base = tg.x * 2048;
    device const float *r = l + (ulong)tg.y * a.stride;
    float v[64];
    for (uint i = 0; i < 64; i++) { const uint id = base + i * 32 + lane; v[i] = id < a.n_vocab ? r[id] : -INFINITY; }
    float best = -INFINITY; uint at = 0;
    for (uint i = 0; i < 64; i++) if (v[i] > best) { best = v[i]; at = i; }
    for (uint j = 0; j < 16; j++) {
        const float m = simd_max(best);
        const uint w = simd_min(best == m ? lane : 32u);
        if (lane == w) {
            device df_cand &c = o[((ulong)tg.y * nb + tg.x) * 16 + j];
            c.v = m; c.id = base + at * 32 + lane;
            v[at] = -INFINITY; best = -INFINITY;
            for (uint i = 0; i < 64; i++) if (v[i] > best) { best = v[i]; at = i; }
        }
    }
}

// The largest logit of a run (the first one, if several are equal) and the next largest.
struct df_two { float v, v2; uint id, pad; };
kernel void df_best(device const float *l [[buffer(0)]], device df_two *o [[buffer(1)]], constant df_top_args &a [[buffer(2)]],
                    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint nb = (a.n_vocab + 2047) / 2048, base = tg.x * 2048;
    device const float *r = l + (ulong)tg.y * a.stride;
    float v = -INFINITY, v2 = -INFINITY;
    uint at = 0xffffffffu;
    for (uint i = 0; i < 64; i++) {
        const uint id = base + i * 32 + lane;
        const float x = id < a.n_vocab ? r[id] : -INFINITY;
        if (x > v) { v2 = v; v = x; at = id; } else v2 = max(v2, x);
    }
    const float m = simd_max(v);
    const uint id = simd_min(v == m ? at : 0xffffffffu);
    const float m2 = simd_max(at == id ? v2 : v);
    if (lane == 0) { device df_two &c = o[(ulong)tg.y * nb + tg.x]; c.v = m; c.v2 = m2; c.id = id; c.pad = 0; }
}

kernel void df_copy(device const float4 *x [[buffer(0)]], device float4 *y [[buffer(1)]], uint i [[thread_position_in_grid]]) { y[i] = x[i]; }
// rows of the trunk's activations into the tap: [row][column][n]
kernel void df_tap(device const float4 *x [[buffer(0)]], device float4 *y [[buffer(1)]], constant uint3 &a [[buffer(2)]],
                   uint2 g [[thread_position_in_grid]]) { y[g.y * a.y + a.z + g.x] = x[g.y * a.x + g.x]; }
