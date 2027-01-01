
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
        // Load & widen C activation columns once (4*C float4s) instead of truncating all R rows to half4 and widening back per FMA.
        float4 xv[4][C];
        DF_UNROLL for (uint i = 0; i < 4; i++) {
            device const half4 *xp = xg + (h * 4 + i) * 4;
            DF_UNROLL for (uint j = 0; j < C; j++) xv[i][j] = float4(xp[j]);
        }
        DF_UNROLL for (uint r = 0; r < R; r++) {
            float4 f[4];
            gx_w16(wt + (ulong)min(r0 + r, w.n_out - 1) * w.row_bytes, h, w, f);
            DF_UNROLL for (uint i = 0; i < 4; i++) {
                DF_UNROLL for (uint j = 0; j < C; j++) {
                    acc[r][j] = fma(f[i].x, xv[i][j].x, acc[r][j]);
                    acc[r][j] = fma(f[i].y, xv[i][j].y, acc[r][j]);
                    acc[r][j] = fma(f[i].z, xv[i][j].z, acc[r][j]);
                    acc[r][j] = fma(f[i].w, xv[i][j].w, acc[r][j]);
                }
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
struct df_args { uint n, T, xs, ys, nh, nkv, W, pos0, nctx, side, add, half_out, hd; float eps, freq; };

// y = x / rms(x) * w, plain (ys > 0) and packed (256 threads, register-cached for n <= 8192)
kernel void df_rms(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],
                   device float *y [[buffer(2)]], device half4 *p [[buffer(3)]], constant df_args &a [[buffer(4)]],
                   uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[8];
    const uint n4 = a.n / 4;
    device const float4 *xr = (device const float4 *)(x + (ulong)t * a.xs), *wr = (device const float4 *)w;
    device float4 *yr = (device float4 *)(y + (ulong)t * a.ys);
    float4 reg[8];
    float s = 0.0f;
    if (n4 <= 2048) {
        DF_UNROLL for (uint k = 0; k < 8; k++) {
            const uint i = k * 256 + tid;
            const float4 v = i < n4 ? xr[i] : float4(0.0f);
            reg[k] = v;
            s += dot(v, v);
        }
    } else {
        for (uint i = tid; i < n4; i += 256) { const float4 v = xr[i]; s += dot(v, v); }
    }
    s = simd_sum(s);
    if (lane == 0) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float tot = lane < 8 ? part[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0) part[0] = 1.0f / sqrt(tot / float(a.n) + a.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float sc = part[0];
    if (n4 <= 2048) {
        DF_UNROLL for (uint k = 0; k < 8; k++) {
            const uint i = k * 256 + tid;
            if (i < n4) {
                const float4 v = reg[k] * sc * wr[i];
                if (a.ys > 0) yr[i] = v;
                *df_slot(p, a.n, t, i) = half4(v);
            }
        }
    } else {
        for (uint i = tid; i < n4; i += 256) {
            const float4 v = xr[i] * sc * wr[i];
            if (a.ys > 0) yr[i] = v;
            *df_slot(p, a.n, t, i) = half4(v);
        }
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

// Per head (hd = 64 or 128): optional rms norm with weight, optional rotary embedding over the halves.
// half_out: fp16 rows of the K ring, at a.ys + t (block) or pos % W (context).
// a.add: 0 = norm + rope, 1 = copy only (V), 2 = rope only, 3 = norm only.
kernel void df_qk(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],
                  device float *y [[buffer(2)]], constant df_args &a [[buffer(3)]], constant float4 *f [[buffer(4)]],
                  uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint pos = a.pos0 + tg.y;
    const uint h4 = a.hd / 4, h8 = h4 / 2;
    device const float4 *xr = (device const float4 *)(x + (ulong)tg.y * a.xs + tg.x * a.hd);
    const ulong row = a.half_out ? (a.ys ? a.ys + tg.y : pos % a.W) : tg.y;
    const ulong at = row * a.nh * h4 + tg.x * h4;   // in vectors of 4
    float4 v = lane < h4 ? xr[lane] : float4(0.0f);
    const bool do_norm = (a.add == 0 || a.add == 3);
    const bool do_rope = (a.add == 0 || a.add == 2);
    if (do_norm) {
        const float s = 1.0f / sqrt(simd_sum(dot(v, v)) / float(a.hd) + a.eps);
        if (lane < h4) v *= s * ((device const float4 *)w)[lane];
    }
    if (do_rope) {
        const float4 o = simd_shuffle_xor(v, h8);
        const uint l = lane & (h8 - 1);
        const float4 th = float(pos) * exp2(-log2(a.freq) * (float4(0, 1, 2, 3) + float(l * 4)) / float(a.hd / 2)) * f[l];
        const float4 c = cos(th) * f[16].x, sn = sin(th) * f[16].x;
        v = lane < h8 ? v * c - o * sn : o * sn + v * c;
    }
    if (lane < h4) {
        if (a.half_out) ((device half4 *)y)[at + lane] = half4(v);
        else ((device float4 *)y)[at + lane] = v;
    }
}

// Block rows against the context ring (W rows) and the block's own K/V (rows
// W ..), causal unless (a.add & 1), window W unless (a.add & 2) (block_uniform / full attn),
// one lane per 4 dims. A head's keys are dealt out to a.side simdgroups (segments);
// each keeps its softmax as a running maximum, so no score is stored, and df_merge combines them.
// x4 tokens a vector, G4 vectors. Rows go in groups of G4 * 4.
// A segment in part: T * 32 vectors of values, then G4 maxima and G4 sums.
// A simdgroup reads 8 keys and their values at once, one wait for memory; its lanes then add up
// the 8 x T scores together (gx_sums), each takes the exponential of its own and passes it on
// through threadgroup memory.
template <uint G4>
static inline void df_attn_t(device const float *q, device const half4 *k, device const half4 *v, device float4 *part,
                             constant df_args &a, uint hq, uint seg, uint grp, uint lane, threadgroup float (*sc)[33]) {
    constexpr uint T = G4 * 4, K = 8;
    const uint t0 = grp * T, hk = hq / (a.nh / a.nkv), h4 = a.hd / 4;
    const bool non_causal = (a.add & 1u) != 0;
    const bool ctx_all    = (a.add & 2u) != 0;
    const float scale = 1.0f / sqrt(float(a.hd));
    float4 qv[T], acc[T], mx[G4], sm[G4];
    DF_UNROLL for (uint t = 0; t < T; t++) {
        qv[t] = (lane < h4 ? ((device const float4 *)(q + (ulong)min(t0 + t, a.T - 1) * a.n + hq * a.hd))[lane] : float4(0.0f)) * scale;
        acc[t] = 0.0f;
    }
    DF_UNROLL for (uint g = 0; g < G4; g++) { mx[g] = -INFINITY; sm[g] = 0.0f; }
    const uint nk = a.nctx + a.T, c_ = lane / 4, i_ = lane % 4;
    for (uint j0 = seg; j0 < nk; j0 += a.side * K) {
        half4 kv[K], vv[K];
        const uint r0 = (a.pos0 + a.W - 1 - j0) % a.W;   // j: distance - 1 for the context, which is shorter than W
        DF_UNROLL for (uint c = 0; c < K; c++) {
            const uint j = j0 + c * a.side < nk ? j0 + c * a.side : j0;
            const uint d = j - j0, row = j >= a.nctx ? a.W + j - a.nctx : r0 >= d ? r0 - d : r0 + a.W - d;
            const ulong at = ((ulong)row * a.nkv + hk) * h4 + min(lane, h4 - 1);
            kv[c] = k[at]; vv[c] = v[at];
        }
        float4 kvf[K];
        DF_UNROLL for (uint c = 0; c < K; c++) kvf[c] = float4(kv[c]);
        DF_UNROLL for (uint g = 0; g < G4; g++) {
            float u[32];
            DF_UNROLL for (uint c = 0; c < K; c++) DF_UNROLL for (uint i = 0; i < 4; i++) {
                const float4 z = kvf[c], x = qv[g * 4 + i];
                u[c * 4 + i] = fma(x.w, z.w, fma(x.z, z.z, fma(x.y, z.y, x.x * z.x)));
            }
            const uint j = j0 + c_ * a.side, t = t0 + g * 4 + i_;
            const bool ok = j < nk && (j >= a.nctx ? non_causal || t >= j - a.nctx : ctx_all || j + 1 + t < a.W);
            const float w = gx_sums<32>(u, lane), x = ok ? w : -INFINITY;
            float y = max(x, mx[g][i_]);   // largest of token i_ so far
            DF_UNROLL for (uint o = 4; o < 32; o *= 2) y = max(y, simd_shuffle(y, ushort(lane ^ o)));
            const float e = x > -INFINITY ? fast::exp2((x - y) * 1.44269504f) : 0.0f;
            const float kp = mx[g][i_] > -INFINITY ? fast::exp2((mx[g][i_] - y) * 1.44269504f) : 0.0f;
            sc[g][lane] = e;
            float es = e;
            DF_UNROLL for (uint o = 4; o < 32; o *= 2) es += simd_shuffle(es, ushort(lane ^ o));
            const float4 keep = float4(simd_broadcast(kp, 0), simd_broadcast(kp, 1), simd_broadcast(kp, 2), simd_broadcast(kp, 3));
            const float4 add_s = float4(simd_broadcast(es, 0), simd_broadcast(es, 1), simd_broadcast(es, 2), simd_broadcast(es, 3));
            mx[g] = float4(simd_broadcast(y, 0), simd_broadcast(y, 1), simd_broadcast(y, 2), simd_broadcast(y, 3));
            sm[g] = sm[g] * keep + add_s;
            DF_UNROLL for (uint i = 0; i < 4; i++) acc[g * 4 + i] *= keep[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        DF_UNROLL for (uint c = 0; c < K; c++) {
            const float4 vf = float4(vv[c]);
            DF_UNROLL for (uint g = 0; g < G4; g++) DF_UNROLL for (uint i = 0; i < 4; i++)
                acc[g * 4 + i] = fma(sc[g][c * 4 + i], vf, acc[g * 4 + i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device float4 *o = part + ((grp * a.nh + hq) * a.side + seg) * (T * 32 + 2 * G4);
    DF_UNROLL for (uint t = 0; t < T; t++) o[t * 32 + lane] = lane < h4 ? acc[t] : float4(0.0f);
    if (lane == 0) DF_UNROLL for (uint g = 0; g < G4; g++) { o[T * 32 + g] = mx[g]; o[T * 32 + G4 + g] = sm[g]; }
}
template <uint G4>
static inline void df_merge_t(device const float4 *part, device half4 *p, constant df_args &a, uint hq, uint grp, uint lane) {
    constexpr uint T = G4 * 4, N = T * 32 + 2 * G4;
    const uint h4 = a.hd / 4;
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
    DF_UNROLL for (uint t = 0; t < T; t++) if (grp * T + t < a.T && lane < h4) *df_slot(p, a.n, grp * T + t, hq * h4 + lane) = half4(o[t] / z[t / 4][t % 4]);
}
#define DF_ATTN(NAME, MERGE, G4) \
kernel void NAME(device const float *q [[buffer(0)]], device const half4 *k [[buffer(1)]], device const half4 *v [[buffer(2)]], \
                 device float4 *part [[buffer(3)]], constant df_args &a [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], \
                 uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup float sc[G4][33]; \
    df_attn_t<G4>(q, k, v, part, a, tg.x, tg.y, tg.z, lane, sc); \
} \
kernel void MERGE(device const float4 *part [[buffer(0)]], device half4 *p [[buffer(1)]], constant df_args &a [[buffer(2)]], \
                  uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) { \
    df_merge_t<G4>(part, p, a, tg.x, tg.y, lane); \
}
DF_ATTN(df_attn4, df_merge4, 1)
DF_ATTN(df_attn8, df_merge8, 2)

// Per row: the 16 largest of every 2048 logits, for the host to merge (256 threads, 8 register values/thread).
struct df_top_args { uint n_vocab, stride; };
struct df_cand { float v; uint id; };
kernel void df_top(device const float *l [[buffer(0)]], device df_cand *o [[buffer(1)]], constant df_top_args &a [[buffer(2)]],
                   uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sm[8];
    threadgroup uint  si[8];
    const uint nb = (a.n_vocab + 2047) / 2048, base = tg.x * 2048;
    device const float *r = l + (ulong)tg.y * a.stride;
    float v[8];
    DF_UNROLL for (uint i = 0; i < 8; i++) {
        const uint id = base + i * 256 + tid;
        v[i] = id < a.n_vocab ? r[id] : -INFINITY;
    }
    float best = -INFINITY; uint at = 0;
    DF_UNROLL for (uint i = 0; i < 8; i++) if (v[i] > best) { best = v[i]; at = i; }
    for (uint j = 0; j < 16; j++) {
        const float wm = simd_max(best);
        const uint wl = simd_min(best == wm ? tid : 0xffffffffu);
        if (lane == 0) { sm[sg] = wm; si[sg] = wl; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            const float x = lane < 8 ? sm[lane] : -INFINITY;
            const uint ix = lane < 8 ? si[lane] : 0xffffffffu;
            const float gm = simd_max(x);
            const uint gw = simd_min(x == gm ? ix : 0xffffffffu);
            if (lane == 0) { sm[0] = gm; si[0] = gw; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == si[0]) {
            device df_cand &c = o[((ulong)tg.y * nb + tg.x) * 16 + j];
            c.v = sm[0]; c.id = base + at * 256 + tid;
            DF_UNROLL for (uint i = 0; i < 8; i++) if (i == at) v[i] = -INFINITY;
            best = -INFINITY; at = 0;
            DF_UNROLL for (uint i = 0; i < 8; i++) if (v[i] > best) { best = v[i]; at = i; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// The largest logit of a run (the first one, if several are equal) and the next largest (256 threads, coalesced float4).
struct df_two { float v, v2; uint id, pad; };
kernel void df_best(device const float *l [[buffer(0)]], device df_two *o [[buffer(1)]], constant df_top_args &a [[buffer(2)]],
                    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sm1[8], sm2[8];
    threadgroup uint  sid[8];
    const uint nb = (a.n_vocab + 2047) / 2048, base = tg.x * 2048;
    device const float *r = l + (ulong)tg.y * a.stride;
    float v = -INFINITY, v2 = -INFINITY;
    uint at = 0xffffffffu;
    DF_UNROLL for (uint k = 0; k < 2; k++) {
        const uint id0 = base + (k * 256 + tid) * 4;
        if (id0 + 4 <= a.n_vocab) {
            const float4 x4 = *(device const float4 *)(r + id0);
            DF_UNROLL for (uint q = 0; q < 4; q++) {
                const float x = x4[q];
                const uint id = id0 + q;
                if (x > v) { v2 = v; v = x; at = id; } else v2 = max(v2, x);
            }
        } else {
            DF_UNROLL for (uint q = 0; q < 4; q++) {
                const uint id = id0 + q;
                const float x = id < a.n_vocab ? r[id] : -INFINITY;
                if (x > v) { v2 = v; v = x; at = id; } else v2 = max(v2, x);
            }
        }
    }
    const float wm = simd_max(v);
    const uint wid = simd_min(v == wm ? at : 0xffffffffu);
    const float wm2 = simd_max(at == wid ? v2 : v);
    if (lane == 0) { sm1[sg] = wm; sm2[sg] = wm2; sid[sg] = wid; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        const float x1 = lane < 8 ? sm1[lane] : -INFINITY;
        const float x2 = lane < 8 ? sm2[lane] : -INFINITY;
        const uint ix = lane < 8 ? sid[lane] : 0xffffffffu;
        const float m = simd_max(x1);
        const uint raw_id = simd_min(x1 == m ? ix : 0xffffffffu);
        const uint id = raw_id < a.n_vocab ? raw_id : 0u;
        const float m2 = simd_max(ix == raw_id ? x2 : x1);
        if (lane == 0) { device df_two &c = o[(ulong)tg.y * nb + tg.x]; c.v = m; c.v2 = m2; c.id = id; c.pad = 0; }
    }
}

kernel void df_copy(device const float4 *x [[buffer(0)]], device float4 *y [[buffer(1)]], uint i [[thread_position_in_grid]]) { y[i] = x[i]; }
// rows of the trunk's activations into the tap: [row][column][n]
kernel void df_tap(device const float4 *x [[buffer(0)]], device float4 *y [[buffer(1)]], constant uint3 &a [[buffer(2)]],
                   uint2 g [[thread_position_in_grid]]) { y[g.y * a.y + a.z + g.x] = x[g.y * a.x + g.x]; }

// Inkling 2 DSpark context mix: rms_norm(sum_c mix[c] * tap[t, c]) * nw.
// a.n = n_embd, a.side = n_tap, a.ys = stride of y in floats, a.add = pack into p,
// a.half_out = ring write at (a.pos0 + t) % a.W.
kernel void df_ctx_mix(device const float4 *tap [[buffer(0)]], device const float *mix [[buffer(1)]],
                       device const float4 *nw [[buffer(2)]], device float *y [[buffer(3)]], device half4 *p [[buffer(4)]],
                       constant df_args &a [[buffer(5)]], uint t [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[8];
    const uint n4 = a.n / 4;
    device const float4 *tr = tap + (ulong)t * a.side * n4;
    const ulong row = a.half_out ? (a.pos0 + t) % a.W : t;
    device float4 *yr = (device float4 *)(y + row * a.ys);
    float4 reg[8];
    float s = 0.0f;
    if (n4 <= 2048) {
        DF_UNROLL for (uint k = 0; k < 8; k++) {
            const uint i = k * 256 + tid;
            float4 acc = 0.0f;
            if (i < n4) {
                for (uint c = 0; c < a.side; c++) acc = fma(mix[c], tr[c * n4 + i], acc);
                s += dot(acc, acc);
            }
            reg[k] = acc;
        }
    } else {
        for (uint i = tid; i < n4; i += 256) {
            float4 acc = 0.0f;
            for (uint c = 0; c < a.side; c++) acc = fma(mix[c], tr[c * n4 + i], acc);
            yr[i] = acc;
            s += dot(acc, acc);
        }
    }
    s = simd_sum(s);
    if (lane == 0) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float tot = lane < 8 ? part[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0) part[0] = 1.0f / sqrt(tot / float(a.n) + a.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float sc = part[0];
    if (n4 <= 2048) {
        DF_UNROLL for (uint k = 0; k < 8; k++) {
            const uint i = k * 256 + tid;
            if (i < n4) {
                const float4 v = reg[k] * sc * nw[i];
                yr[i] = v;
                if (a.add) *df_slot(p, a.n, t, i) = half4(v);
            }
        }
    } else {
        for (uint i = tid; i < n4; i += 256) {
            const float4 v = yr[i] * sc * nw[i];
            yr[i] = v;
            if (a.add) *df_slot(p, a.n, t, i) = half4(v);
        }
    }
}

// ---- DSpark Markov head (vanilla & RNN/f_rnn, matching llama-dflash2 dspark.cpp) ----
// flags: bit 0 = is_rnn, bit 1 = has_f_rnn, bit 2 = has_w2_b, bit 3 = has_conf, bit 4 = has_conf_b
struct df_mk_args { uint n, R, n_vocab, lim, slot, blk_row, frnn_row, flags; float cap; };
struct df_mk_part { float m, se; uint id, pad; };
struct df_mk_out { uint id; float prob; };

kernel void df_markov_prep(device const half4 *mw1 [[buffer(0)]], device const float4 *m_state [[buffer(1)]],
                           device const float4 *hid [[buffer(2)]], device const float4 *frnn [[buffer(3)]],
                           device const uint *m_prev [[buffer(4)]], device float4 *m_vec [[buffer(5)]],
                           device half4 *p [[buffer(6)]], constant df_mk_args &a [[buffer(7)]],
                           uint i [[thread_position_in_grid]]) {
    const uint prev = min(m_prev[0], a.n_vocab - 1);
    const uint r4 = a.R / 4;
    if (!(a.flags & 1u)) {
        if (i >= r4) return;
        const half4 v = mw1[(ulong)prev * r4 + i];
        m_vec[i] = float4(v);
        *df_slot(p, a.R, 0, i) = v;
        return;
    }
    const uint n4 = a.n / 4, has_f = (a.flags & 2u) ? n4 : 0;
    const uint tot = 2 * r4 + n4 + has_f;
    if (i >= tot) return;
    float4 v;
    if (i < r4) v = (a.slot == 0) ? float4(0.0f) : m_state[i];
    else if (i < 2 * r4) v = float4(mw1[(ulong)prev * r4 + (i - r4)]);
    else if (i < 2 * r4 + n4) v = hid[(ulong)a.blk_row * n4 + (i - 2 * r4)];
    else v = frnn[(ulong)a.frnn_row * n4 + (i - 2 * r4 - n4)];
    *df_slot(p, tot * 4, 0, i) = half4(v);
}

kernel void df_markov_rnn_act(device const float4 *y [[buffer(0)]], device const float4 *jb [[buffer(1)]],
                              device float4 *m_state [[buffer(2)]], device float4 *m_vec [[buffer(3)]],
                              device half4 *p [[buffer(4)]], constant df_mk_args &a [[buffer(5)]],
                              uint i [[thread_position_in_grid]]) {
    const uint r4 = a.R / 4;
    if (i >= r4) return;
    const float4 j0 = y[i] + jb[i];
    const float4 j1 = y[r4 + i] + jb[r4 + i];
    const float4 j2 = y[2 * r4 + i] + jb[2 * r4 + i];
    const float4 gate = 1.0f / (1.0f + exp(-j0));
    const float4 cand = tanh(j1);
    const float4 st = (a.slot == 0) ? float4(0.0f) : m_state[i];
    m_state[i] = cand + gate * (st - cand);
    const float4 mk = tanh(j2);
    m_vec[i] = mk;
    *df_slot(p, a.R, 0, i) = half4(mk);
}

kernel void df_markov_best(device const float *base [[buffer(0)]], device const float *bias [[buffer(1)]],
                           device const float *w2_b [[buffer(2)]], device df_mk_part *m_part [[buffer(3)]],
                           constant df_mk_args &a [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sm[8], se_s[8];
    threadgroup uint  sid[8];
    const uint b0 = tg * 2048;
    const bool has_b = (a.flags & 4u) != 0;
    float v[8];
    float best = -INFINITY;
    uint best_id = 0xffffffffu;
    DF_UNROLL for (uint k = 0; k < 8; k++) {
        const uint id = b0 + k * 256 + tid;
        float x = -INFINITY;
        if (id < a.lim) {
            x = base[id] + bias[id] + (has_b ? w2_b[id] : 0.0f);
            if (a.cap > 0.0f) x = a.cap * tanh(x / a.cap);
            if (x > best || (x == best && id < best_id)) { best = x; best_id = id; }
        }
        v[k] = x;
    }
    const float wm = simd_max(best);
    const uint wid = simd_min(best == wm ? best_id : 0xffffffffu);
    if (lane == 0) { sm[sg] = wm; sid[sg] = wid; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        const float x = lane < 8 ? sm[lane] : -INFINITY;
        const uint ix = lane < 8 ? sid[lane] : 0xffffffffu;
        const float gm = simd_max(x);
        const uint gid = simd_min(x == gm ? ix : 0xffffffffu);
        if (lane == 0) { sm[0] = gm; sid[0] = gid; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float m = sm[0];
    float se = 0.0f;
    if (m > -INFINITY) {
        DF_UNROLL for (uint k = 0; k < 8; k++) {
            const uint id = b0 + k * 256 + tid;
            if (id < a.lim) se += fast::exp2((v[k] - m) * 1.44269504f);
        }
    }
    const float wse = simd_sum(se);
    if (lane == 0) se_s[sg] = wse;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        const float tot = simd_sum(lane < 8 ? se_s[lane] : 0.0f);
        if (lane == 0) m_part[tg] = (df_mk_part){ m, tot, sid[0], 0 };
    }
}

kernel void df_markov_pick(device const df_mk_part *m_part [[buffer(0)]], device const float4 *conf_w [[buffer(1)]],
                           device const float *conf_b [[buffer(2)]], device const float4 *hid [[buffer(3)]],
                           device const float4 *m_vec [[buffer(4)]], device uint *m_prev [[buffer(5)]],
                           device df_mk_out *m_out [[buffer(6)]], constant df_mk_args &a [[buffer(7)]],
                           uint lane [[thread_index_in_simdgroup]]) {
    const uint nb = (a.lim + 2047) / 2048;
    float m = -INFINITY;
    uint best_id = 0xffffffffu;
    for (uint i = lane; i < nb; i += 32) {
        const df_mk_part pt = m_part[i];
        if (pt.m > m || (pt.m == m && pt.id < best_id)) { m = pt.m; best_id = pt.id; }
    }
    const float gm = simd_max(m);
    const uint gid = simd_min(m == gm ? best_id : 0xffffffffu);
    float se = 0.0f;
    for (uint i = lane; i < nb; i += 32) {
        const df_mk_part pt = m_part[i];
        if (pt.m > -INFINITY && gm > -INFINITY) se += pt.se * exp(pt.m - gm);
    }
    const float Z = simd_sum(se);
    float prob;
    if (a.flags & 8u) {
        const uint n4 = a.n / 4, r4 = a.R / 4;
        device const float4 *hr = hid + (ulong)a.blk_row * n4;
        float dv = 0.0f;
        for (uint i = lane; i < n4; i += 32) dv += dot(conf_w[i], hr[i]);
        for (uint i = lane; i < r4; i += 32) dv += dot(conf_w[n4 + i], m_vec[i]);
        const float b = (a.flags & 16u) ? conf_b[0] : 0.0f;
        prob = 1.0f / (1.0f + exp(-(simd_sum(dv) + b)));
    } else {
        prob = Z > 0.0f ? 1.0f / Z : 0.0f;
    }
    if (lane == 0) {
        m_prev[0] = gid;
        m_out[a.slot] = (df_mk_out){ gid, prob };
    }
}
