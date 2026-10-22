// vmm_probe.cpp - does this card support the elastic K/V?
//
// Strata 0.1.47 grew an elastic (adaptive) K/V cache: --kv-grow makes the K/V's VRAM range grow
// with the context instead of being sized for the maximum context up front.  On CUDA it uses the
// driver's virtual memory management; on HIP it needs the ROCm 6+ path
// (hipMemAddressReserve / hipMemCreate / hipMemMap, 2 MiB chunks) that upstream added on
// 2026-10-18 (3980a5ce) precisely because "until then every AMD card printed --kv-grow is off".
//
// The gate is one device attribute: hipDeviceAttributeVirtualMemoryManagementSupported.
// This probe asks for it, so the question "would --kv-grow do anything on this box?" is answered
// without building the engine.
//
//   g++ -O1 -D__HIP_PLATFORM_AMD__ vmm_probe.cpp -o vmm_probe \
//       -I $ROCM/usr/include -L $ROCM/usr/lib64 -lamdhip64 -Wl,-rpath,$ROCM/usr/lib64
//   HSA_OVERRIDE_GFX_VERSION=10.1.2 LD_LIBRARY_PATH=$ROCM/usr/lib64:$ROCM/usr/lib64 ./vmm_probe
//
// Measured on this 5600M (ROCm 7.1.1, the community tree, gfx1012 as 10.1.2):
//
//   dev 0: AMD Radeon Pro 5600M  VMM supported=1
//
// So the elastic K/V is available here - it is only the engine that is eight versions behind.
#include <hip/hip_runtime.h>

#include <cstdio>

int main() {
    int n = 0;
    if (hipGetDeviceCount(&n) != hipSuccess || n == 0) {
        std::printf("no HIP device\n");
        return 1;
    }
    for (int d = 0; d < n && d < 2; ++d) {
        hipDeviceProp_t p{};
        if (hipGetDeviceProperties(&p, d) != hipSuccess) {
            std::printf("dev %d: no properties\n", d);
            continue;
        }
        int vmm = -1;
        hipDeviceGetAttribute(&vmm, hipDeviceAttributeVirtualMemoryManagementSupported, d);
        std::printf("dev %d: %s  VMM supported=%d  -> %s\n", d, p.name, vmm,
                    vmm ? "the elastic K/V (--kv-grow) can run" : "--kv-grow stays off");
    }
    return 0;
}
