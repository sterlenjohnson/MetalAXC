// Sustained streaming read with a tunable amount of arithmetic per loaded 16-byte element, so the GPU stays busy long
// enough for 1 Hz sampling of utilization / clocks / power. Usage: ./metal_sustain ALU_OPS SECONDS
// ALU_OPS = dependent FMAs per float (0 = pure streaming). Prints achieved GB/s over the whole run.
import Metal
import Foundation

let alu = CommandLine.arguments.count > 1 ? Int(CommandLine.arguments[1])! : 0
let seconds = CommandLine.arguments.count > 2 ? Double(CommandLine.arguments[2])! : 5
guard let dev = MTLCopyAllDevices().first(where: { $0.name.contains("AMD") || $0.name.contains("Radeon") }) else { exit(1) }
let queue = dev.makeCommandQueue()!
let nElems: UInt32 = 67_108_864, bytes = Int(nElems) * 16
let data = dev.makeBuffer(length: bytes, options: .storageModePrivate)!
let out = dev.makeBuffer(length: 1024 * 256 * 4, options: .storageModePrivate)!
do { let cb = queue.makeCommandBuffer()!; let b = cb.makeBlitCommandEncoder()!
     b.fill(buffer: data, range: 0..<bytes, value: 0x3C); b.endEncoding(); cb.commit(); cb.waitUntilCompleted() }
let src = """
#include <metal_stdlib>
using namespace metal;
kernel void k(device const uint4* data [[buffer(0)]], device float* out [[buffer(1)]], constant uint& n [[buffer(2)]],
              uint tid [[thread_position_in_grid]], uint T [[threads_per_grid]]) {
    float4 acc = float4(0);
    for (uint base = tid; base < n; base += T * 8u) {
        for (uint k = 0; k < 8u; ++k) {
            uint i = base + k * T;
            if (i < n) {
                float4 x = float4(data[i] & 0xFFFFu);
                for (uint c = 0; c < \(alu)u; ++c) x = fma(x, 1.0001f, 0.5f);
                acc += x;
            }
        }
    }
    out[tid] = acc.x + acc.y + acc.z + acc.w;
}
"""
let pso = try! dev.makeComputePipelineState(function: try! dev.makeLibrary(source: src, options: nil).makeFunction(name: "k")!)
let t0 = Date(); var passes = 0
while Date().timeIntervalSince(t0) < seconds {
    let cb = queue.makeCommandBuffer()!; let e = cb.makeComputeCommandEncoder()!
    e.setComputePipelineState(pso); e.setBuffer(data, offset: 0, index: 0); e.setBuffer(out, offset: 0, index: 1)
    var n = nElems; e.setBytes(&n, length: 4, index: 2)
    for _ in 0..<20 {   // 20 back-to-back passes per command buffer keeps the GPU saturated
        e.dispatchThreadgroups(MTLSize(width: 1024, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        e.memoryBarrier(scope: .buffers)
    }
    e.endEncoding(); cb.commit(); cb.waitUntilCompleted(); passes += 20
}
let el = Date().timeIntervalSince(t0)
print(String(format: "alu=%d  %.1f GB/s over %.1f s (%d passes)", alu, Double(passes) * Double(bytes) / el / 1e9, el, passes))
