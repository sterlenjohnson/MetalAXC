// Native Metal quantized matrix-vector multiply (Q4_K, Q8_0, ggml layouts) on the AMD GPU: the decode hot loop.
// Purpose: the fastest achievable matvec on this card, to compare with llama.cpp's Vulkan kernels.
//
// Build:  swiftc -O qmv_metal.swift -o qmv_metal -framework Metal
// Check:  ./qmv_metal --check     every variant vs a CPU reference on tiny shapes; exit 1 if max_rel_err > 2e-3
// Bench:  ./qmv_metal             CSV on stdout (fmt,M,K,variant,median_us,gbps,max_rel_err), device on stderr.
//         Each shape/format/variant is verified on its first 256 rows, then timed: 3 warm-up + 20 timed command
//         buffers, each with 10 back-to-back dispatches separated by memory barriers; median us per dispatch.
//         gbps counts weight bytes only. Weights live in private (VRAM) buffers; shapes under 256 MB get 8 copies
//         that dispatches cycle through, so no dispatch reads weights still sitting in the 4 MB L2.
//
// Variants (all generated from one MSL template via preprocessor macros):
//   A_r{1,2,4}      one simdgroup per threadgroup computes R rows; x loaded once, reused across the R rows; scalar loads
//   B_w{64,128,256} W/32 simdgroups per threadgroup, one row each; scalar loads; simd_sum, no shared memory
//   C_w{..}_u{1,2}  like B, widest aligned loads (Q4_K: uint4 header + uint4 qs chunk, 16-byte aligned;
//                   Q8_0: uint words of a 68-byte block pair, 4-byte aligned), float4 x, fma; U blocks in flight
import Metal
import Foundation

func err(_ s: String) { FileHandle.standardError.write((s + "\n").data(using: .utf8)!) }

let checkMode = CommandLine.arguments.contains("--check")
guard let dev = MTLCopyAllDevices().first(where: { $0.name.contains("AMD") || $0.name.contains("Radeon") }) else {
    err("no AMD Metal device"); exit(1)
}
err("device: \(dev.name)")
let queue = dev.makeCommandQueue()!

// MARK: - formats

enum Fmt: String { case q4k = "q4_K", q8 = "q8_0" }
func rowBytes(_ f: Fmt, _ K: Int) -> Int { f == .q4k ? (K / 256) * 144 : (K / 32) * 34 }

// Float16 is unavailable on x86_64 macOS: convert bit patterns by hand.
func halfBits(_ v: Float) -> UInt16 { // normal-range values only (we only encode 0.01..0.1)
    let b = v.bitPattern
    let sign = UInt16((b >> 16) & 0x8000)
    let e = Int((b >> 23) & 0xFF) - 127 + 15
    precondition(e > 0 && e < 31, "half out of normal range")
    var m = (b & 0x7FFFFF) >> 13
    let rest = b & 0x1FFF
    var ee = UInt32(e)
    if rest > 0x1000 || (rest == 0x1000 && (m & 1) == 1) { m += 1; if m == 0x400 { m = 0; ee += 1 } }
    return sign | UInt16(ee << 10) | UInt16(m)
}
func halfToFloat(_ h: UInt16) -> Double {
    let s: Double = (h & 0x8000) != 0 ? -1 : 1
    let e = Int((h >> 10) & 0x1F), m = Double(h & 0x3FF)
    if e == 0 { return s * m * pow(2, -24) }
    if e == 31 { return m == 0 ? s * .infinity : .nan }
    return s * (1 + m / 1024) * pow(2, Double(e - 15))
}

struct XorShift { var s: UInt64
    mutating func next() -> UInt64 { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s }
    mutating func unit() -> Double { Double(next() >> 11) / Double(1 << 53) }
}

// Fill a weight matrix in place: random bytes, then sane half-float d (and dmin) fields.
func fillWeights(_ f: Fmt, _ p: UnsafeMutablePointer<UInt8>, M: Int, K: Int, seed: UInt64) {
    var rng = XorShift(s: seed)
    let n = M * rowBytes(f, K)
    p.withMemoryRebound(to: UInt64.self, capacity: n / 8) { q in for i in 0..<(n / 8) { q[i] = rng.next() } }
    for i in (n / 8 * 8)..<n { p[i] = UInt8(truncatingIfNeeded: rng.next()) }
    let bs = f == .q4k ? 144 : 34, nHalves = f == .q4k ? 2 : 1
    for blk in 0..<(n / bs) {
        for h in 0..<nHalves {
            let v = halfBits(Float(0.01 + 0.09 * rng.unit()))
            p[blk * bs + 2 * h] = UInt8(v & 0xFF); p[blk * bs + 2 * h + 1] = UInt8(v >> 8)
        }
    }
}

// Plain CPU dequantizer straight from the ggml definition; Double accumulation.
func cpuRef(_ f: Fmt, _ w: UnsafePointer<UInt8>, _ x: [Float], rows: Int, K: Int) -> [Double] {
    let rb = rowBytes(f, K)
    var y = [Double](repeating: 0, count: rows)
    var deq = [Double](repeating: 0, count: K)
    for r in 0..<rows {
        let row = w + r * rb
        if f == .q8 {
            for ib in 0..<(K / 32) {
                let b = row + ib * 34
                let d = halfToFloat(UInt16(b[0]) | UInt16(b[1]) << 8)
                for i in 0..<32 { deq[ib * 32 + i] = d * Double(Int8(bitPattern: b[2 + i])) }
            }
        } else {
            for ib in 0..<(K / 256) {
                let b = row + ib * 144
                let d = halfToFloat(UInt16(b[0]) | UInt16(b[1]) << 8)
                let dmin = halfToFloat(UInt16(b[2]) | UInt16(b[3]) << 8)
                let sc = b + 4, qs = b + 16
                for j in 0..<8 {
                    let s: Int, m: Int
                    if j < 4 { s = Int(sc[j] & 63); m = Int(sc[j + 4] & 63) }
                    else { s = Int(sc[j + 4] & 0xF) | Int(sc[j - 4] >> 6) << 4; m = Int(sc[j + 4] >> 4) | Int(sc[j] >> 6) << 4 }
                    for i in 0..<32 {
                        let byte = qs[32 * (j / 2) + i]
                        let q = (j % 2 == 0) ? Int(byte & 0xF) : Int(byte >> 4)
                        deq[ib * 256 + 32 * j + i] = d * Double(s) * Double(q) - dmin * Double(m)
                    }
                }
            }
        }
        var acc = 0.0
        for k in 0..<K { acc += deq[k] * Double(x[k]) }
        y[r] = acc
    }
    return y
}

// MARK: - kernels

let template = """
#include <metal_stdlib>
using namespace metal;
#ifndef R
#define R 1
#endif
#ifndef U
#define U 1
#endif

#if defined(FMT_Q4K)
// ggml get_scale_min_k4, from a byte pointer to scales[12]
inline void scale_min_ptr(uint j, device const uchar* q, thread float& sc, thread float& m) {
    if (j < 4) { sc = float(q[j] & 63); m = float(q[j + 4] & 63); }
    else { sc = float((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4)); m = float((q[j + 4] >> 4) | ((q[j] >> 6) << 4)); }
}
// scales byte k (0..11) from the 16-byte block header loaded as uint4 (scales start at header byte 4)
inline uint sb(uint4 h, uint k) { uint w = k < 4 ? h.y : (k < 8 ? h.z : h.w); return (w >> (8 * (k & 3))) & 255u; }
inline void scale_min_h(uint j, uint4 h, thread float& sc, thread float& m) {
    uint lo = j >= 4 ? j - 4 : 0;
    float s_lo = float(sb(h, j) & 63), m_lo = float(sb(h, j + 4) & 63);
    float s_hi = float((sb(h, j + 4) & 0xF) | ((sb(h, lo) >> 6) << 4));
    float m_hi = float((sb(h, j + 4) >> 4) | ((sb(h, j) >> 6) << 4));
    sc = j < 4 ? s_lo : s_hi; m = j < 4 ? m_lo : m_hi;
}
#endif

kernel void qmv(device const uchar* W [[buffer(0)]], device const float* x [[buffer(1)]],
                device float* y [[buffer(2)]], constant uint2& MK [[buffer(3)]],
                uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                uint lane [[thread_index_in_simdgroup]]) {
    const uint M = MK.x, K = MK.y;
    const uint row0 = (tg * NSG + sg) * R;
    if (row0 >= M) return;                       // uniform across the simdgroup
    float acc[R];
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;

#if defined(FMT_Q8) && defined(KIND_SCALAR)
    // 4 lanes per block (8 weights each), 8 blocks per simdgroup step
    const uint nb = K / 32; const ulong rb = ulong(nb) * 34;
    const uint il = lane & 3, ibs = lane >> 2;
    for (uint ib = ibs; ib < nb; ib += 8) {
        device const float4* xp = (device const float4*)(x + ib * 32 + il * 8);
        const float4 x0 = xp[0], x1 = xp[1];
        for (int r = 0; r < R; ++r) {
            const uint row = min(row0 + r, M - 1);
            device const uchar* b = W + ulong(row) * rb + ulong(ib) * 34;
            const float d = float(*(device const half*)b);
            device const char* q = (device const char*)(b + 2 + il * 8);
            float s = float(q[0]) * x0.x;
            s = fma(float(q[1]), x0.y, s); s = fma(float(q[2]), x0.z, s); s = fma(float(q[3]), x0.w, s);
            s = fma(float(q[4]), x1.x, s); s = fma(float(q[5]), x1.y, s); s = fma(float(q[6]), x1.z, s);
            s = fma(float(q[7]), x1.w, s);
            acc[r] = fma(d, s, acc[r]);
        }
    }
#elif defined(FMT_Q8) && defined(KIND_VEC)
    // Block pairs are 68 bytes and 4-byte aligned (17 uint words). 16 lanes per pair, 4 weights per lane:
    // lane l<8 -> block 0 bytes 2+4l.. (straddles words l, l+1); lane l>=8 -> block 1 bytes 4l+4.. (= word l+1).
    const uint nb = K / 32, np = nb / 2; const ulong rb = ulong(nb) * 34;
    const uint l = lane & 15, pps = lane >> 4;
    device const uchar* rowp = W + ulong(row0) * rb;
    for (uint p = pps; p < np; p += 2 * U) {
        uint wa[U], wb[U], wd[U]; float4 xv[U]; float valid[U];
        for (int u = 0; u < U; ++u) {
            const uint pu = p + 2 * u; valid[u] = pu < np ? 1.0f : 0.0f;
            const uint pc = min(pu, np - 1);
            device const uint* wp = (device const uint*)(rowp + ulong(pc) * 68);
            wa[u] = wp[l]; wb[u] = wp[l + 1]; wd[u] = wp[l < 8 ? 0 : 8];
            xv[u] = *(device const float4*)(x + pc * 64 + l * 4);
        }
        for (int u = 0; u < U; ++u) {
            const uint qw = l < 8 ? ((wa[u] >> 16) | (wb[u] << 16)) : wb[u];
            const half2 dh = as_type<half2>(wd[u]);
            const float d = l < 8 ? float(dh.x) : float(dh.y);
            acc[0] = fma(d * valid[u], dot(float4(as_type<char4>(qw)), xv[u]), acc[0]);
        }
    }
#elif defined(FMT_Q4K) && defined(KIND_SCALAR)
    // 8 lanes per 256-weight block; lane il covers qs bytes 32g+off .. +16 (g = il/2, off = 16*(il&1)),
    // i.e. weights 64g+off+i (low nibble, sub-block 2g) and 64g+32+off+i (high nibble, sub-block 2g+1).
    const uint nb = K / 256; const ulong rb = ulong(nb) * 144;
    const uint il = lane & 7, ibs = lane >> 3, g = il >> 1, off = (il & 1) * 16;
    for (uint ib = ibs; ib < nb; ib += 4) {
        device const float* xp = x + ib * 256 + 64 * g + off;
        float xl[16], xh[16]; float sxl = 0.0f, sxh = 0.0f;
        for (int i = 0; i < 16; ++i) { xl[i] = xp[i]; xh[i] = xp[32 + i]; sxl += xl[i]; sxh += xh[i]; }
        for (int r = 0; r < R; ++r) {
            const uint row = min(row0 + r, M - 1);
            device const uchar* b = W + ulong(row) * rb + ulong(ib) * 144;
            const float d = float(*(device const half*)b), dmin = float(*(device const half*)(b + 2));
            float s0, m0, s1, m1;
            scale_min_ptr(2 * g, b + 4, s0, m0); scale_min_ptr(2 * g + 1, b + 4, s1, m1);
            device const uchar* q = b + 16 + 32 * g + off;
            float sl = 0.0f, sh = 0.0f;
            for (int i = 0; i < 16; ++i) { const uchar v = q[i]; sl = fma(float(v & 15), xl[i], sl); sh = fma(float(v >> 4), xh[i], sh); }
            acc[r] += d * (s0 * sl + s1 * sh) - dmin * (m0 * sxl + m1 * sxh);
        }
    }
#elif defined(FMT_Q4K) && defined(KIND_VEC)
    // Same lane mapping as the scalar kernel; block = 9 aligned uint4s: [header d,dmin,scales] [qs 0..7].
    const uint nb = K / 256; const ulong rb = ulong(nb) * 144;
    const uint il = lane & 7, ibs = lane >> 3, g = il >> 1, off = (il & 1) * 16;
    device const uchar* rowp = W + ulong(row0) * rb;
    for (uint ib = ibs; ib < nb; ib += 4 * U) {
        uint4 hd[U], qv[U]; float valid[U]; uint ibc[U];
        for (int u = 0; u < U; ++u) {
            const uint ibu = ib + 4 * u; valid[u] = ibu < nb ? 1.0f : 0.0f; ibc[u] = min(ibu, nb - 1);
            device const uint4* bp = (device const uint4*)(rowp + ulong(ibc[u]) * 144);
            hd[u] = bp[0]; qv[u] = bp[1 + 2 * g + (il & 1)];
        }
        for (int u = 0; u < U; ++u) {
            device const float4* xp = (device const float4*)(x + ibc[u] * 256 + 64 * g + off);
            float sl = 0.0f, sh = 0.0f, sxl = 0.0f, sxh = 0.0f;
            for (int w = 0; w < 4; ++w) {
                const float4 xl = xp[w], xh = xp[8 + w];
                const uint v = qv[u][w];
                const float4 lo = float4(v & 15u, (v >> 8) & 15u, (v >> 16) & 15u, (v >> 24) & 15u);
                const float4 hi = float4((v >> 4) & 15u, (v >> 12) & 15u, (v >> 20) & 15u, (v >> 28) & 15u);
                sl += dot(lo, xl); sh += dot(hi, xh);
                sxl += (xl.x + xl.y) + (xl.z + xl.w); sxh += (xh.x + xh.y) + (xh.z + xh.w);
            }
            const half2 dd = as_type<half2>(hd[u].x);
            float s0, m0, s1, m1;
            scale_min_h(2 * g, hd[u], s0, m0); scale_min_h(2 * g + 1, hd[u], s1, m1);
            const float part = float(dd.x) * (s0 * sl + s1 * sh) - float(dd.y) * (m0 * sxl + m1 * sxh);
            acc[0] = fma(valid[u], part, acc[0]);
        }
    }
#else
#error "define FMT_Q8/FMT_Q4K and KIND_SCALAR/KIND_VEC"
#endif

    for (int r = 0; r < R; ++r) {
        const float t = simd_sum(acc[r]);
        if (lane == 0 && row0 + r < M) y[row0 + r] = t;
    }
}
"""

struct Variant { let id: String; let vec: Bool; let nsg: Int; let r: Int; let u: Int
    var rowsPerTG: Int { nsg * r }
}
let variants: [Variant] = [
    Variant(id: "A_r1", vec: false, nsg: 1, r: 1, u: 1),
    Variant(id: "A_r2", vec: false, nsg: 1, r: 2, u: 1),
    Variant(id: "A_r4", vec: false, nsg: 1, r: 4, u: 1),
    Variant(id: "B_w64", vec: false, nsg: 2, r: 1, u: 1),
    Variant(id: "B_w128", vec: false, nsg: 4, r: 1, u: 1),
    Variant(id: "B_w256", vec: false, nsg: 8, r: 1, u: 1),
    Variant(id: "C_w64_u2", vec: true, nsg: 2, r: 1, u: 2),
    Variant(id: "C_w128_u1", vec: true, nsg: 4, r: 1, u: 1),
    Variant(id: "C_w128_u2", vec: true, nsg: 4, r: 1, u: 2),
    Variant(id: "C_w256_u2", vec: true, nsg: 8, r: 1, u: 2),
]

var psoCache: [String: MTLComputePipelineState] = [:]
func pipeline(_ f: Fmt, _ v: Variant) -> MTLComputePipelineState {
    let key = f.rawValue + v.id
    if let p = psoCache[key] { return p }
    let defs = "#define \(f == .q4k ? "FMT_Q4K" : "FMT_Q8") 1\n#define \(v.vec ? "KIND_VEC" : "KIND_SCALAR") 1\n" +
               "#define NSG \(v.nsg)\n#define R \(v.r)\n#define U \(v.u)\n"
    do {
        let lib = try dev.makeLibrary(source: defs + template, options: nil)
        let p = try dev.makeComputePipelineState(function: lib.makeFunction(name: "qmv")!)
        precondition(p.threadExecutionWidth == 32, "expected simd width 32, got \(p.threadExecutionWidth)")
        precondition(p.maxTotalThreadsPerThreadgroup >= v.nsg * 32, "\(v.id): threadgroup too large for pipeline")
        psoCache[key] = p; return p
    } catch { err("compile failed for \(key): \(error)"); exit(2) }
}

// MARK: - buffers and dispatch

func privateCopy(_ src: MTLBuffer, copies: Int) -> [MTLBuffer] {
    let bufs = (0..<copies).map { _ in dev.makeBuffer(length: src.length, options: .storageModePrivate)! }
    let cb = queue.makeCommandBuffer()!; let blit = cb.makeBlitCommandEncoder()!
    for b in bufs { blit.copy(from: src, sourceOffset: 0, to: b, destinationOffset: 0, size: src.length) }
    blit.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    return bufs
}

func waitOK(_ cb: MTLCommandBuffer) {
    cb.waitUntilCompleted()
    if cb.status != .completed { err("command buffer failed: \(String(describing: cb.error))"); exit(3) }
}

/// Encode `n` dispatches (barrier between), cycling weight buffers starting at `start`. Returns GPU microseconds.
func run(_ pso: MTLComputePipelineState, _ v: Variant, weights: [MTLBuffer], start: Int, n: Int,
         x: MTLBuffer, y: MTLBuffer, M: Int, K: Int) -> Double {
    let cb = queue.makeCommandBuffer()!
    let enc = cb.makeComputeCommandEncoder(dispatchType: .concurrent)!
    enc.setComputePipelineState(pso)
    enc.setBuffer(x, offset: 0, index: 1); enc.setBuffer(y, offset: 0, index: 2)
    var mk: (UInt32, UInt32) = (UInt32(M), UInt32(K)); enc.setBytes(&mk, length: 8, index: 3)
    let groups = (M + v.rowsPerTG - 1) / v.rowsPerTG
    for i in 0..<n {
        if i > 0 { enc.memoryBarrier(scope: .buffers) }
        enc.setBuffer(weights[(start + i) % weights.count], offset: 0, index: 0)
        enc.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: v.nsg * 32, height: 1, depth: 1))
    }
    enc.endEncoding(); cb.commit(); waitOK(cb)
    return (cb.gpuEndTime - cb.gpuStartTime) * 1e6
}

/// Run once and return the max relative error over the first `checkRows` rows.
func verify(_ f: Fmt, _ v: Variant, weights: [MTLBuffer], x: MTLBuffer, y: MTLBuffer, M: Int, K: Int,
            ref: [Double]) -> Double {
    let pso = pipeline(f, v)
    let rows = ref.count
    // poison y so a kernel that writes nothing cannot pass
    do { let cb = queue.makeCommandBuffer()!; let b = cb.makeBlitCommandEncoder()!
         b.fill(buffer: y, range: 0..<(M * 4), value: 0xFF); b.endEncoding(); cb.commit(); waitOK(cb) }
    _ = run(pso, v, weights: weights, start: 0, n: 1, x: x, y: y, M: M, K: K)
    let rb = dev.makeBuffer(length: rows * 4, options: .storageModeShared)!
    let cb = queue.makeCommandBuffer()!; let b = cb.makeBlitCommandEncoder()!
    b.copy(from: y, sourceOffset: 0, to: rb, destinationOffset: 0, size: rows * 4); b.endEncoding(); cb.commit(); waitOK(cb)
    let got = rb.contents().bindMemory(to: Float.self, capacity: rows)
    var worst = 0.0
    for i in 0..<rows {
        let e = abs(Double(got[i]) - ref[i]) / (abs(ref[i]) + 1e-3)
        if e.isNaN { return .nan }
        worst = max(worst, e)
    }
    return worst
}

struct Problem { let weights: [MTLBuffer]; let x: MTLBuffer; let y: MTLBuffer; let ref: [Double]; let bytes: Int }
func makeProblem(_ f: Fmt, M: Int, K: Int, copies: Int, checkRows: Int) -> Problem {
    let bytes = M * rowBytes(f, K)
    let staging = dev.makeBuffer(length: bytes, options: .storageModeShared)!
    let wp = staging.contents().bindMemory(to: UInt8.self, capacity: bytes)
    fillWeights(f, wp, M: M, K: K, seed: 0x9E3779B97F4A7C15 ^ UInt64(M &* 31 &+ K))
    var rng = XorShift(s: 0xD1B54A32D192ED03 ^ UInt64(K))
    let xs = (0..<K).map { _ in Float(2 * rng.unit() - 1) }
    let ref = cpuRef(f, wp, xs, rows: min(checkRows, M), K: K)
    let weights = privateCopy(staging, copies: copies)
    let xStage = xs.withUnsafeBytes { dev.makeBuffer(bytes: $0.baseAddress!, length: K * 4, options: .storageModeShared)! }
    let x = privateCopy(xStage, copies: 1)[0]
    let y = dev.makeBuffer(length: M * 4, options: .storageModePrivate)!
    return Problem(weights: weights, x: x, y: y, ref: ref, bytes: bytes)
}

func median(_ v: [Double]) -> Double { let s = v.sorted(); return s[s.count / 2] }
let tol = 2e-3

// MARK: - main

if checkMode {
    var failed = false
    print("fmt,M,K,variant,max_rel_err,status")
    for f in [Fmt.q8, .q4k] {
        for (M, K) in [(64, 256), (192, 768), (37, 1280)] {   // 37 rows: partial threadgroups; 768/1280: K/256 odd
            let p = makeProblem(f, M: M, K: K, copies: 1, checkRows: M)
            for v in variants {
                let e = verify(f, v, weights: p.weights, x: p.x, y: p.y, M: M, K: K, ref: p.ref)
                let ok = e <= tol
                if !ok { failed = true }
                print("\(f.rawValue),\(M),\(K),\(v.id),\(String(format: "%.3e", e)),\(ok ? "ok" : "FAIL")")
            }
        }
    }
    err(failed ? "CHECK FAILED" : "all variants within \(tol)")
    exit(failed ? 1 : 0)
}

print("fmt,M,K,variant,median_us,gbps,max_rel_err")
for (M, K) in [(2560, 2560), (4096, 4096), (12288, 4096), (248320, 4096)] {
    for f in [Fmt.q4k, .q8] {
        let bytes = M * rowBytes(f, K)
        let p = makeProblem(f, M: M, K: K, copies: bytes < 256 << 20 ? 8 : 1, checkRows: 256)
        for v in variants {
            let e = verify(f, v, weights: p.weights, x: p.x, y: p.y, M: M, K: K, ref: p.ref)
            if !(e <= tol) { err("WARNING: \(f.rawValue) \(M)x\(K) \(v.id) max_rel_err \(e) exceeds \(tol)") }
            let pso = pipeline(f, v)
            var times: [Double] = [], start = 0
            for iter in 0..<23 {
                let t = run(pso, v, weights: p.weights, start: start, n: 10, x: p.x, y: p.y, M: M, K: K)
                start += 10
                if iter >= 3 { times.append(t / 10) }
            }
            let m = median(times)
            print("\(f.rawValue),\(M),\(K),\(v.id),\(String(format: "%.1f", m)),\(String(format: "%.1f", Double(p.bytes) / m / 1e3)),\(String(format: "%.2e", e))")
            fflush(stdout)
        }
    }
}
