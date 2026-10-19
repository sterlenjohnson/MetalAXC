# Is the port faster? The port against llama.cpp's Vulkan kernel, same GPU

Short answer: **not yet.** At the shapes that matter, on the same GPU and the same activation
format, llama.cpp's Vulkan mmvq sustains about **1.4x more weight bandwidth** than this port
(196-223 GB/s against 140-162 GB/s). The port wins one shape, which turns out to be a shape where
llama.cpp's own variant selection collapses. The strategic finding from `RESULTS.txt` is unaffected
either way: the host-visible path is capped at 6.8 GB/s, twenty times below the kernel, so what
matters for a model that does not fit in VRAM is residency, not the matvec.

## Methodology

Both engines run their production decode kernel over the same weight bytes, with the same Q8_1
activation format and integer dot product, on the AMD Radeon Pro 5600M (RADV NAVI12, 8 GB HBM2,
**394 GB/s peak**, 4 MiB L2).

llama.cpp:

    git clone --depth 1 https://github.com/ggml-org/llama.cpp      # master 42b7003
    cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DGGML_NATIVE=OFF \
          -DCMAKE_PREFIX_PATH=$HOME/lin_work/sysroot/usr \
          -DSPIRV-Headers_DIR=$HOME/lin_work/sysroot/usr/share/cmake/SPIRV-Headers \
          -DVulkan_INCLUDE_DIR=$HOME/lin_work/sysroot/usr/include \
          -DVulkan_LIBRARY=$HOME/lin_work/sysroot/usr/lib64/libvulkan.so \
          -DVulkan_GLSLC_EXECUTABLE=$HOME/lin_work/sysroot/usr/bin/glslc
    ./build/bin/test-backend-ops perf -b Vulkan0 -o MUL_MAT -p 'type_a=q[45]_K'

Which kernel that exercises, checked in the source rather than assumed: the backend reports
`int dot: 1` for this device, `ggml_vk_should_use_mmvq` returns true for RADV whenever `k >= 2048`
(these shapes are k = 4096 and k = 14336), and with `integer_dot_product && src1->type == F32 &&
contiguous && (ne11*ne10) % 4 == 0` the backend sets `quantize_y` and takes its
`..._q4_k_q8_1_f32` / `..._q5_k_q8_1_f32` pipelines - the int8 q8_1 path, the same algorithm family
as `mmvq_q4_k.comp` and `mmvq_q5_k.comp`. Raw output: `AB-llamacpp-raw.txt`.

This port, at the identical shapes, with the parity check still running:

    python3 tools/gen_fixture.py --out FX --type q4_k --rows 4096 --cols 14336
    ./build/mmvq_parity FX --quiet --bench 200              # quantize + 2 barriers + mmvq, one submit
    ./build/mmvq_parity FX --quiet --bench 200 --bench-mmvq # mmvq alone: the kernel's own bandwidth
    ./build/mmvq_parity FX --quiet --bench 200 --bench-sync # submit and wait per sample

`--bench-mmvq` exists because the first thing to settle was whether this harness's own quantize
dispatch and two barriers were inflating the kernel. They are not: at 14336 x 4096 the pair takes
237.13 us and mmvq alone 235.77 us, 0.6% apart. The kernel's bandwidth is the kernel's.

## The numbers

Q4_K, n = 1, as `MUL_MAT` reports it (`m` rows of `k` weights per token):

| shape | weights | llama.cpp us/run | llama.cpp GB/s | port us (mmvq) | port GB/s | faster |
| --- | --- | --- | --- | --- | --- | --- |
| m=6144, k=4096 | 14.2 MB | 71.48 | 198.0 | 120.83 | 117.2 | llama.cpp 1.69x |
| m=14336, k=4096 | 33.0 MB | 168.27 | 196.3 | 235.77 | 140.1 | llama.cpp 1.40x |
| m=4096, k=14336 | 33.0 MB | 151.85 | 217.5 | 224.07 | 147.4 | llama.cpp 1.48x |
| m=4096, k=4096 | 9.4 MB | 178.94 | 52.7 | 96.88 | 97.4 | port 1.85x |

Q5_K, the down projections:

| shape | weights | llama.cpp us/run | llama.cpp GB/s | port us (mmvq) | port GB/s | faster |
| --- | --- | --- | --- | --- | --- | --- |
| m=4096, k=14336 | 38.5 MB | 181.04 | 223.0 | 249.90 | 161.6 | llama.cpp 1.38x |
| m=14336, k=4096 | 38.5 MB | not in its test set | - | 254.91 | 158.4 | - |
| m=4096, k=4096 | 11.0 MB | not in its test set | - | 98.74 | 116.8 | - |

Peak for reference: 394 GB/s. llama.cpp is at 50-57% of it, this port at 36-41%.

## Two caveats that limit how far the numbers can be pushed

1. **llama.cpp's n = 1 timings are not reproducible run to run.** Re-running the m=4096/k=4096 case
   on its own gave 339.45 and 342.65 us/run against the 178.94 us/run of the long sweep - a 1.9x
   swing for identical work. This port reproduces to better than 1% across separate invocations
   (96.62 / 96.88 / 97.28 us at m=4096/k=4096 in three different modes). Only the large shapes, with
   thousands of samples, are trustworthy for llama.cpp; that is why the verdict rests on them.
2. **Neither is close to peak.** 394 GB/s of HBM2 leaves room for a GEMV well above 223 GB/s, so both
   kernels leave bandwidth on the floor and the comparison is "which is less far off", not "which is
   good".

## Why the port is behind, and what would fix it

The gap is structural, in how bytes are asked for, not in the arithmetic:

* **This port keeps the CUDA launch shape exactly**: one workgroup of 128 lanes per output row
  (`local_size_x = 32, local_size_y = 4`), each lane issuing 4-byte weight loads 16 bytes apart
  (`vl[0]` and `vl[1]` from `qs`, plus the `qh` words for Q5_K). A warp covers 64 contiguous bytes per
  block, then jumps a whole 176-byte block, and the activation words are re-read by every row.
* **llama.cpp walks a whole 256-element superblock per lane group** (`mul_mat_vec_q4_k.comp`,
  `calc_superblock`) and processes `NUM_ROWS` output rows per workgroup, so activation reads are
  amortized across rows and each lane's work is wider.
* The two candidate fixes, both keeping the dot and scale math identical so the existing parity
  harness still gates them: widen each lane's load to one `uint4` (16 contiguous bytes = 32 elements
  = exactly one nibble half-block, one scale, one Q8_1 block, so the laning stays clean), and give
  each workgroup 2-4 rows so the Q8_1 activations are read once per row group instead of once per row.

Target for that work: >= 200 GB/s at 33 MB, measured the same way, with `tools/verify_all.sh` green.

## What this does not change

`RESULTS.txt` measures the same kernel with its weights in host-visible GTT at **6.80-6.83 GB/s**,
against 98-162 GB/s in VRAM. Closing a 1.4x kernel gap does nothing about a 20x memory-placement gap.
For a 35B-class model (the file on that machine is 22.85 GB) on an 8 GB card, most experts are not
resident, so the wall is the host path and the ranking between these two kernels is second-order.
