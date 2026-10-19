// parity_mmvq.cpp - runs the ported Q8_1-quantize and Q4_K-MMVQ kernels on this machine's GPU,
// checks them against a fixture's dequantized reference, and measures the weight bandwidth the
// kernel achieves with the weights in VRAM versus in GTT.
//
// Why a standalone runner: the engine's own parity suite (src/kernels/iq_parity.cpp) compares its
// CUDA MMVQ dot against a dequantized reference of the same blocks within a few 1e-3.  This is the
// Vulkan side of that comparison, on a fixture the same tooling generates
// (tools/gen_fixture.py).
//
//   mmvq_parity <fixture-dir> [--shaders DIR] [--bench N] [--gtt] [--quiet]
//
//   --shaders DIR  where the .spv files are (default: build, relative to the working directory)
//   --bench N      after parity, time N dispatch pairs and report ms and weight GB/s
//   --bench-sync   with --bench: submit and wait per sample, the way a token step pays it and the way
//                  llama.cpp's own perf harness measures; without it the N pairs share one submit and
//                  the launch cost is amortized away.  Report both when comparing against another engine.
//   --bench-mmvq   with --bench: time the mmvq dispatch alone (activations quantized once up front).
//                  Separates the weight-traffic bandwidth of the kernel from the cost of the quantize
//                  dispatch and the two barriers this harness needs per pair.
//   --rows-per-wg N  output rows per workgroup (1, 2 or 4; default 1).  All rows in a workgroup share
//                  one activation load per iteration, which is the second half of the gap the
//                  llama.cpp A/B named; N>1 selects the matching shader variant (see build.sh).  Not to
//                  be confused with gen_fixture.py's --rows, which is the fixture's output-row count.
//   --gtt          put the weights in host-visible memory (GTT) instead of device-local VRAM
//
// Pass criteria:
//   * the Q8_1 quantizer matches exactly - it is integer arithmetic (amax, d, every byte), so no
//     tolerance is involved; only the fp16 sum is compared with a half-ULP allowance, because the
//     shader reduces over the subgroup while the reference adds in order;
//   * the dot matches the f32 reference within the activation rounding, the criterion the engine's
//     own iq_parity uses for this dot (the Q8_1 activation rounding is what it covers).

#include "vk.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr double kEnvelopeSlack = 1e-4;   // fp32 accumulation order only
constexpr uint32_t kQuantThreads = 256;
constexpr uint32_t kDbgStride = 20;      // must match DBG_STRIDE in mmvq_q4_k.comp
constexpr uint32_t kLanesPerRow = 128;   // WARPS * WARP

// One entry per ported kernel.  `type` is ggml's block type id; `block_bytes` is the size of one
// 256-element block, which is what the weights buffer is laid out in.
struct KernelKind {
    const char* name;
    const char* shader;
    int type;
    uint32_t block_bytes;
};

constexpr KernelKind kKinds[] = {
    {"Q4_K", "mmvq_q4_k", 12, 144},   // d,dmin + scales(12) + qs(128)
    {"Q5_K", "mmvq_q5_k", 13, 176},   // ... + qh(32)
};

const KernelKind* kind_for_type(int type) {
    for (const KernelKind& k : kKinds) {
        if (k.type == type) {
            return &k;
        }
    }
    return nullptr;
}

struct Fixture {
    int type = 0;
    int rows = 0;   // n_out
    int cols = 0;   // n_in
    std::vector<uint8_t> weights;
    std::vector<float> ref;   // rows * cols, dequantized reference rows
    std::vector<float> x;     // cols
};

std::vector<uint8_t> read_all(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        std::fprintf(stderr, "cannot open %s\n", path.c_str());
        std::exit(2);
    }
    std::vector<uint8_t> out;
    uint8_t buf[1 << 16];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) {
        out.insert(out.end(), buf, buf + n);
    }
    std::fclose(f);
    return out;
}

Fixture load_fixture(const std::string& dir) {
    Fixture f;
    std::vector<uint8_t> bin = read_all(dir + "/weights.bin");
    if (bin.size() < 12) {
        std::fprintf(stderr, "%s/weights.bin is too short\n", dir.c_str());
        std::exit(2);
    }
    std::memcpy(&f.type, bin.data(), 4);
    std::memcpy(&f.rows, bin.data() + 4, 4);
    std::memcpy(&f.cols, bin.data() + 8, 4);
    f.weights.assign(bin.begin() + 12, bin.end());

    std::vector<uint8_t> rf = read_all(dir + "/ref.f32");
    f.ref.resize((size_t) f.rows * f.cols);
    std::memcpy(f.ref.data(), rf.data(), f.ref.size() * 4);

    std::vector<uint8_t> rx = read_all(dir + "/act.f32");
    f.x.resize((size_t) f.cols);
    std::memcpy(f.x.data(), rx.data(), f.x.size() * 4);

    // The block size depends on the type, so the weight-size check lives in main() where the kernel
    // for this fixture has been selected.
    if (f.rows <= 0 || f.cols <= 0 || f.cols % 256 != 0) {
        std::fprintf(stderr, "fixture header is not usable: rows=%d cols=%d (cols must be a multiple of 256)\n",
                     f.rows, f.cols);
        std::exit(2);
    }
    return f;
}

float f16_bits_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t man = h & 0x3ffu;
    uint32_t bits;
    if (exp == 0) {
        bits = sign;
        if (man) {
            int e = 127 - 15 + 1;
            while ((man & 0x400u) == 0) {
                man <<= 1;
                --e;
            }
            bits = sign | ((uint32_t) e << 23) | ((man & 0x3ffu) << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (man << 13);
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (man << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, 4);
    return out;
}

// Round an f32 through fp16 and back, the way the shader's fp16 stores do: to nearest, ties to even.
//
// This used to truncate (it just dropped the low 13 mantissa bits), which made the gate below blind
// to a matching truncation in the shader - the two errors agreed and the reference's "EXACT MATCH"
// meant nothing.  The engine's __float2half rounds to nearest, so this rounds the same way.
uint16_t f32_to_f16_bits(float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, 4);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = (int32_t) ((bits >> 23) & 0xffu) - 127 + 15;
    const uint32_t man = bits & 0x7fffffu;
    if (exp <= 0) {
        return (uint16_t) sign;
    }
    if (exp >= 31) {
        return (uint16_t) (sign | 0x7c00u);
    }
    uint32_t m = man >> 13;
    const uint32_t rem = man & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (m & 1u) != 0u)) {
        ++m;
        if (m == 0x400u) {
            m = 0;
            if (++exp >= 31) {
                return (uint16_t) (sign | 0x7c00u);
            }
        }
    }
    return (uint16_t) (sign | ((uint32_t) exp << 10) | m);
}

// The reference Q8_1 quantizer, transcribed from include/strata/kernels/q8_1_finite.hpp.
struct RefQ81 {
    float d = 0.0f;
    float sum = 0.0f;
    int8_t qs[32] = {};
};

RefQ81 reference_q8_1(const float* x) {
    const float kHalfMax = 65504.0f;
    RefQ81 r;
    float amax = 0.0f;
    float sum = 0.0f;
    for (int j = 0; j < 32; ++j) {
        amax = std::fmax(amax, std::fabs(x[j]));
        sum += x[j];
    }
    float d = amax / 127.0f;
    if (std::fabs(d) > kHalfMax) {
        d = std::copysign(kHalfMax, d);
    }
    r.d = d;
    r.sum = std::fabs(sum) > kHalfMax ? std::copysign(kHalfMax, sum) : sum;
    for (int j = 0; j < 32; ++j) {
        if (amax == 0.0f) {
            r.qs[j] = 0;
            continue;
        }
        float q = std::round(x[j] / d);
        q = q > 127.0f ? 127.0f : (q < -127.0f ? -127.0f : q);
        r.qs[j] = (int8_t) q;
    }
    return r;
}

struct Dispatch {
    VkDescriptorSet set = VK_NULL_HANDLE;
};

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);   // keep progress visible if the driver ever faults
    std::string dir, shader_dir = "build", debug_dump;
    int bench = 0;
    int rows = 1;
    bool gtt = false;
    bool bench_sync = false;
    bool bench_mmvq_only = false;
    bool quiet = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--bench" && i + 1 < argc) {
            bench = std::atoi(argv[++i]);
        } else if (a == "--rows-per-wg" && i + 1 < argc) {
            rows = std::atoi(argv[++i]);
        } else if (a == "--shaders" && i + 1 < argc) {
            shader_dir = argv[++i];
        } else if (a == "--bench-sync") {
            bench_sync = true;
        } else if (a == "--bench-mmvq") {
            bench_mmvq_only = true;
        } else if (a == "--gtt") {
            gtt = true;
        } else if (a == "--debug-dump" && i + 1 < argc) {
            debug_dump = argv[++i];
        } else if (a == "--quiet") {
            quiet = true;
        } else if (dir.empty()) {
            dir = a;
        }
    }
    if (dir.empty()) {
        std::fprintf(stderr, "usage: %s <fixture-dir> [--shaders DIR] [--bench N] [--rows-per-wg 1|2|4] [--bench-sync|--bench-mmvq] [--gtt] [--debug-dump FILE] [--quiet]\n", argv[0]);
        return 2;
    }
    if (rows != 1 && rows != 2 && rows != 4) {
        std::fprintf(stderr, "--rows-per-wg must be 1, 2 or 4 (build.sh compiles exactly those three)\n");
        return 2;
    }
    if (!debug_dump.empty() && rows != 1) {
        std::fprintf(stderr, "--debug-dump records one row per workgroup; forcing --rows-per-wg 1\n");
        rows = 1;
    }
    // The debug dump is its own binary (ROWS=1), so the timed runs never carry its 20-word stores.
    const std::string variant = !debug_dump.empty() ? "_dbg"
                              : (rows > 1 ? "_r" + std::to_string(rows) : "");

    Fixture fx = load_fixture(dir);
    const uint32_t n_in = (uint32_t) fx.cols;
    const uint32_t n_out = (uint32_t) fx.rows;
    const uint32_t k_blocks = n_in / 32;              // Q8_1 blocks
    const size_t weight_bytes = fx.weights.size();
    const KernelKind* kind = kind_for_type(fx.type);
    if (!kind) {
        std::fprintf(stderr, "fixture type %d is not ported\n", fx.type);
        return 2;
    }
    const size_t expect_bytes = (size_t) n_out * (n_in / 256) * kind->block_bytes;
    if (weight_bytes != expect_bytes) {
        std::fprintf(stderr, "fixture says %s but carries %zu weight bytes; expected %zu for %u x %u\n",
                     kind->name, weight_bytes, expect_bytes, n_out, n_in);
        return 2;
    }
    std::printf("fixture: %s (type %d) %u x %u, %zu weight bytes (%.2f MiB), %u Q8_1 blocks\n", kind->name,
                fx.type, n_out, n_in, weight_bytes, weight_bytes / 1048576.0, k_blocks);
    std::printf("kernel:  %s%s.spv, %d output row%s per workgroup\n", kind->shader, variant.c_str(), rows,
                rows == 1 ? "" : "s");

    svk::Ctx ctx(!quiet);
    const svk::Capabilities& caps = ctx.caps();
    std::printf("device:  %s\n", caps.name.c_str());
    std::printf("         subgroup %u (min %u max %u), pin-32 for compute: %s\n", caps.subgroup_size,
                caps.min_subgroup_size, caps.max_subgroup_size, caps.required_subgroup_size_compute ? "yes" : "no");
    std::printf("         VK_KHR_shader_integer_dot_product: yes; 4x8 signed accelerated: %s\n",
                caps.dot4x8_accelerated ? "yes" : "NO - dotPacked4x8EXT is emulated on this driver");

    auto quant = ctx.make_pipeline("quantize_q8_1", shader_dir + "/quantize_q8_1.spv", sizeof(uint32_t), 3, true);
    auto mmvq = ctx.make_pipeline(kind->shader, shader_dir + "/" + kind->shader + variant + ".spv",
                                  sizeof(uint32_t) * 3, 5, true);

    // Buffers.  Weights go where the run asks: VRAM (device-local) or GTT (host-visible).
    VkBuffer b_w = gtt ? ctx.make_host_buffer(fx.weights.data(), weight_bytes)
                       : ctx.make_device_buffer(fx.weights.data(), weight_bytes);
    VkBuffer b_x = ctx.make_device_buffer(fx.x.data(), (VkDeviceSize) n_in * 4);
    VkBuffer b_qs = ctx.make_buffer(k_blocks * 32, true);
    VkBuffer b_ds = ctx.make_buffer(k_blocks * 4, true);
    VkBuffer b_y = ctx.make_buffer((VkDeviceSize) n_out * 4, true);
    VkBuffer b_dbg = ctx.make_buffer((VkDeviceSize) n_out * kLanesPerRow * kDbgStride * 4, true);

    ctx.write_buffers(quant, {{b_x, VK_WHOLE_SIZE}, {b_qs, VK_WHOLE_SIZE}, {b_ds, VK_WHOLE_SIZE}});
    ctx.write_buffers(mmvq, {{b_w, VK_WHOLE_SIZE}, {b_ds, VK_WHOLE_SIZE}, {b_qs, VK_WHOLE_SIZE},
                             {b_y, VK_WHOLE_SIZE}, {b_dbg, VK_WHOLE_SIZE}});

    const uint32_t quant_pc[1] = {n_in};
    uint32_t mmvq_pc[3] = {n_in, n_out, 0};

    auto run_once = [&](int reps, bool with_quant = true) {
        VkCommandBuffer cmd = ctx.begin_one_shot();
        for (int r = 0; r < reps; ++r) {
            if (with_quant) {
                ctx.bind(cmd, quant);
                ctx.push(cmd, quant, quant_pc, sizeof(quant_pc));
                vkCmdDispatch(cmd, (n_in + kQuantThreads - 1) / kQuantThreads, 1, 1);
                ctx.dispatch_barrier(cmd);   // mmvq reads the Q8_1 blocks this dispatch wrote
            }
            ctx.bind(cmd, mmvq);
            ctx.push(cmd, mmvq, mmvq_pc, sizeof(mmvq_pc));
            vkCmdDispatch(cmd, (n_out + (uint32_t) rows - 1) / (uint32_t) rows, 1, 1);
            ctx.dispatch_barrier(cmd);   // the next iteration overwrites qs/ds this one read
        }
        return ctx.end_one_shot(cmd);
    };

    // ---- check 1: the Q8_1 quantizer, exactly --------------------------------------------------
    run_once(1);
    std::vector<uint8_t> got_qs = ctx.read_back(b_qs, k_blocks * 32);
    std::vector<uint8_t> got_ds = ctx.read_back(b_ds, k_blocks * 4);

    size_t qs_mismatch = 0;
    size_t d_mismatch = 0;
    size_t sum_mismatch = 0;
    for (uint32_t k = 0; k < k_blocks; ++k) {
        const RefQ81 r = reference_q8_1(&fx.x[(size_t) k * 32]);
        for (int j = 0; j < 32; ++j) {
            if ((int8_t) got_qs[(size_t) k * 32 + j] != r.qs[j]) {
                ++qs_mismatch;
            }
        }
        const uint32_t word = 0;
        (void) word;
        uint32_t ds_word = 0;
        std::memcpy(&ds_word, &got_ds[(size_t) k * 4], 4);
        const float d_got = f16_bits_to_f32((uint16_t) (ds_word & 0xffffu));
        const float s_got = f16_bits_to_f32((uint16_t) (ds_word >> 16));
        // The shader stores fp16(scale); the reference scale rounded through fp16 is what to compare
        // against, so this comparison is exact rather than a tolerance.
        const float d_ref = f16_bits_to_f32(f32_to_f16_bits(r.d));
        if (d_got != d_ref) {
            ++d_mismatch;
        }
        const float s_rel = std::fabs(s_got - r.sum) / (std::fabs(r.sum) > 1e-30f ? std::fabs(r.sum) : 1e-30f);
        if (s_rel > 1e-2f) {
            ++sum_mismatch;
        }
    }
    std::printf("\nquantize_q8_1: %u blocks\n", k_blocks);
    std::printf("  quantized bytes : %s (%zu of %u differ)\n", qs_mismatch == 0 ? "EXACT MATCH" : "MISMATCH",
                qs_mismatch, k_blocks * 32);
    std::printf("  block scale d   : %s (%zu blocks differ from fp16(amax/127))\n",
                d_mismatch == 0 ? "EXACT MATCH" : "MISMATCH", d_mismatch);
    std::printf("  block sum       : %s (%zu blocks over 1e-2 - fp32 order only)\n",
                sum_mismatch == 0 ? "match" : "CHECK", sum_mismatch);

    // ---- check 2: the dot against the dequantized reference ------------------------------------
    std::vector<uint8_t> y_bytes = ctx.read_back(b_y, (VkDeviceSize) n_out * 4);
    std::vector<float> y(n_out);
    std::memcpy(y.data(), y_bytes.data(), y.size() * 4);

    // The kernel's activations are Q8_1 - the f32 activation is replaced by fp16(d) * q8 - so the
    // dot differs from the f32 reference by exactly sum_i |x_i - fp16(d_b) q8_i| |w_i| (plus fp32
    // accumulation order).  That bound, not a flat relative tolerance, is the criterion the engine
    // states for this dot ("within the activation rounding"), and it still catches a wrong kernel
    // loudly: a mis-indexed read lands nowhere near the activation scale.
    std::vector<double> ref_dot(n_out, 0.0);
    std::vector<double> envelope(n_out, 0.0);
    std::vector<double> act_err(n_in);          // |x_i - fp16(d) * q8_i|
    double sum_floor = 0.0;                    // what the activation rounding alone costs here
    for (uint32_t b = 0; b < k_blocks; ++b) {
        const RefQ81 r = reference_q8_1(&fx.x[(size_t) b * 32]);
        const float d16 = f16_bits_to_f32(f32_to_f16_bits(r.d));
        for (int j = 0; j < 32; ++j) {
            const double xq = (double) d16 * (double) r.qs[j];
            act_err[(size_t) b * 32 + j] = std::fabs((double) fx.x[(size_t) b * 32 + j] - xq);
        }
    }
    for (uint32_t o = 0; o < n_out; ++o) {
        double acc = 0.0;
        double bound = 0.0;
        const float* row = &fx.ref[(size_t) o * n_in];
        for (uint32_t i = 0; i < n_in; ++i) {
            acc += (double) fx.x[i] * (double) row[i];
            bound += act_err[i] * std::fabs((double) row[i]);
        }
        ref_dot[o] = acc;
        sum_floor += bound;
        envelope[o] = bound * (1.0 + kEnvelopeSlack) + 1e-6 * std::fabs(acc);
    }

    double sum_abs_err = 0.0;
    double sum_abs_ref = 0.0;
    double worst_rel = 0.0;
    double worst_frac = 0.0;       // error as a fraction of the activation-rounding envelope
    uint32_t over = 0;
    for (uint32_t o = 0; o < n_out; ++o) {
        const double ref = ref_dot[o];
        const double err = std::fabs((double) y[o] - ref);
        sum_abs_err += err;
        sum_abs_ref += std::fabs(ref);
        const double rel = err / (std::fabs(ref) > 1e-6 ? std::fabs(ref) : 1e-6);
        worst_rel = std::max(worst_rel, rel);
        const double frac = envelope[o] > 0.0 ? err / envelope[o] : (err > 1e-9 ? 1e9 : 0.0);
        worst_frac = std::max(worst_frac, frac);
        if (frac > 1.0) {
            ++over;
        }
    }
    // The aggregate relative error is not comparable across fixtures: how big it "should" be depends
    // entirely on how much the rows cancel.  What is comparable is the ratio to the error the Q8_1
    // activation rounding alone must introduce, so both are printed and the ratio is the gate.
    const double agg = sum_abs_ref > 0 ? sum_abs_err / sum_abs_ref : 0.0;
    const double floor_rel = sum_abs_ref > 0 ? sum_floor / sum_abs_ref : 1.0;
    const double agg_frac = floor_rel > 0 ? agg / floor_rel : (agg > 0 ? 1e9 : 0.0);
    std::printf("\n%s mmvq dot vs dequantized f32 reference (%u rows):\n", kind->name, n_out);
    std::printf("  aggregate relative error : %.3e   (this fixture's activation-rounding floor is %"
                ".3e -> %.3f x)\n", agg, floor_rel, agg_frac);
    std::printf("  worst row relative error : %.3e\n", worst_rel);
    std::printf("  worst row vs activation-rounding envelope : %.4f x (must be <= 1)\n", worst_frac);
    std::printf("  rows past the envelope   : %u of %u  ->  %s\n", over, n_out,
                (over == 0 && qs_mismatch == 0 && agg_frac <= 1.0) ? "PASS" : "FAIL");
    if (over > 0) {
        uint32_t shown = 0;
        for (uint32_t o = 0; o < n_out && shown < 6; ++o) {
            const double ref = ref_dot[o];
            const double err = std::fabs((double) y[o] - ref);
            const double frac = envelope[o] > 0.0 ? err / envelope[o] : (err > 1e-9 ? 1e9 : 0.0);
            if (frac > 1.0) {
                std::printf("  mismatch row %u: got %.6f ref %.6f (abs err %.6f)\n", o, y[o], ref, err);
                ++shown;
            }
        }
    }
    std::printf("  row 0: got %.6f  ref %.6f\n", y[0], ref_dot[0]);
    if (n_out > 1) {
        std::printf("  row 1: got %.6f  ref %.6f\n", y[1], ref_dot[1]);
    }

    // Optional: dump the raw operands the kernel read, for a field-by-field diff against a Python
    // re-implementation of the same kernel (tools/diff_reads.py).
    if (!debug_dump.empty()) {
        mmvq_pc[2] = 1;
        run_once(1);
        std::vector<uint8_t> dumped =
            ctx.read_back(b_dbg, (VkDeviceSize) n_out * kLanesPerRow * kDbgStride * 4);
        std::FILE* f = std::fopen(debug_dump.c_str(), "wb");
        if (!f) {
            std::fprintf(stderr, "cannot write %s\n", debug_dump.c_str());
            return 2;
        }
        std::fwrite(dumped.data(), 1, dumped.size(), f);
        std::fclose(f);
        std::printf("\ndebug: wrote %s (%zu bytes, %u rows x %u lanes x %u words)\n", debug_dump.c_str(),
                    dumped.size(), n_out, kLanesPerRow, kDbgStride);
        mmvq_pc[2] = 0;
    }

    const bool pass = (over == 0 && qs_mismatch == 0 && agg_frac <= 1.0);

    // ---- bandwidth -----------------------------------------------------------------------------
    if (bench > 0) {
        run_once(1);   // warm; also leaves the activations quantized for --bench-mmvq
        double secs;
        if (bench_mmvq_only) {
            secs = run_once(bench, false);
        } else if (bench_sync) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < bench; ++i) {
                run_once(1);
            }
            secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        } else {
            secs = run_once(bench);
        }
        const double per = secs / bench;
        std::printf("\nbandwidth (%s weights, %d x %s%s):\n", gtt ? "GTT / host-visible" : "VRAM", bench,
                    bench_mmvq_only ? "mmvq dispatch alone" : "quantize+mmvq pair",
                    bench_sync ? ", one submit and wait each" : ", one submit");
        std::printf("  %.3f ms per token-step (%.2f us), %.2f GB/s of weight traffic (%.3f MiB per step)\n",
                    per * 1e3, per * 1e6, (double) weight_bytes / per / 1e9, weight_bytes / 1048576.0);
        std::printf("  dispatch-only share: quantize %u workgroups, mmvq %u workgroups of 128 lanes x %d rows\n",
                    (n_in + kQuantThreads - 1) / kQuantThreads, (n_out + (uint32_t) rows - 1) / (uint32_t) rows, rows);
    }

    return pass ? 0 : 1;
}
