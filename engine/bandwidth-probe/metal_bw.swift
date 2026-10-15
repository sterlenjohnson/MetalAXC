// Native Metal twin of vk_bw.cpp: streaming-read bandwidth and per-dispatch overhead on the AMD GPU.
// Build: swiftc -O metal_bw.swift -o metal_bw -framework Metal      Run: ./metal_bw   (CSV on stdout, device on stderr)
import Metal
import Foundation

let devices = MTLCopyAllDevices()
guard let dev = devices.first(where: { $0.name.contains("AMD") || $0.name.contains("Radeon") }) else {
    FileHandle.standardError.write("no AMD Metal device\n".data(using: .utf8)!); exit(1)
}
FileHandle.standardError.write("device: \(dev.name)\n".data(using: .utf8)!)
let queue = dev.makeCommandQueue()!

let nElems: UInt32 = 67_108_864            // uint4 elements = 1 GiB
let bytes = Int(nElems) * 16
let data = dev.makeBuffer(length: bytes, options: .storageModePrivate)!
do { // deterministic non-zero fill
    let cb = queue.makeCommandBuffer()!; let blit = cb.makeBlitCommandEncoder()!
    blit.fill(buffer: data, range: 0..<bytes, value: 0x5A); blit.endEncoding(); cb.commit(); cb.waitUntilCompleted()
}

func source(wg: Int, u: Int) -> String { """
#include <metal_stdlib>
using namespace metal;
kernel void stream(device const uint4* data [[buffer(0)]], device uint* out [[buffer(1)]], constant uint& n [[buffer(2)]],
                   uint tid [[thread_position_in_grid]], uint T [[threads_per_grid]]) {
    uint4 acc = uint4(0);
    for (uint base = tid; base < n; base += T * \(u)u) {
        for (uint k = 0; k < \(u)u; ++k) { uint i = base + k * T; if (i < n) acc ^= data[i]; }
    }
    out[tid] = acc.x ^ acc.y ^ acc.z ^ acc.w;
}
kernel void tiny(device uint* out [[buffer(0)]], uint tid [[thread_position_in_grid]]) { out[tid] = tid; }
""" }

func median(_ v: [Double]) -> Double { let s = v.sorted(); return s[s.count / 2] }

print("test,wg,u,median_us,gbps")
let groups = 1024
let outBuf = dev.makeBuffer(length: groups * 256 * 4, options: .storageModePrivate)!
for wg in [32, 64, 128, 256] {
    for u in [1, 2, 4, 8] {
        let lib = try! dev.makeLibrary(source: source(wg: wg, u: u), options: nil)
        let pso = try! dev.makeComputePipelineState(function: lib.makeFunction(name: "stream")!)
        var times: [Double] = []
        for iter in 0..<23 {
            let cb = queue.makeCommandBuffer()!; let enc = cb.makeComputeCommandEncoder()!
            enc.setComputePipelineState(pso); enc.setBuffer(data, offset: 0, index: 0); enc.setBuffer(outBuf, offset: 0, index: 1)
            var n = nElems; enc.setBytes(&n, length: 4, index: 2)
            enc.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: wg, height: 1, depth: 1))
            enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
            if iter >= 3 { times.append((cb.gpuEndTime - cb.gpuStartTime) * 1e6) }
        }
        let m = median(times)
        print("stream,\(wg),\(u),\(String(format: "%.1f", m)),\(String(format: "%.1f", Double(bytes) / (m * 1e-6) / 1e9))")
    }
}

// Per-dispatch overhead: 1000 trivial dispatches in one command buffer.
print("test,barrier,median_total_us,us_per_dispatch")
let lib = try! dev.makeLibrary(source: source(wg: 32, u: 1), options: nil)
let tiny = try! dev.makeComputePipelineState(function: lib.makeFunction(name: "tiny")!)
func runDispatch(label: String, type: MTLDispatchType, barrier: Bool) {
    var totals: [Double] = []
    for _ in 0..<5 {
        let cb = queue.makeCommandBuffer()!; let enc = cb.makeComputeCommandEncoder(dispatchType: type)!
        enc.setComputePipelineState(tiny); enc.setBuffer(outBuf, offset: 0, index: 0)
        for _ in 0..<1000 {
            enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            if barrier { enc.memoryBarrier(scope: .buffers) }
        }
        enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
        totals.append((cb.gpuEndTime - cb.gpuStartTime) * 1e6)
    }
    let m = median(totals)
    print("dispatch,\(label),\(String(format: "%.1f", m)),\(String(format: "%.3f", m / 1000))")
}
runDispatch(label: "yes", type: .concurrent, barrier: true)
runDispatch(label: "no", type: .concurrent, barrier: false)
runDispatch(label: "serial(metal-only)", type: .serial, barrier: false)
