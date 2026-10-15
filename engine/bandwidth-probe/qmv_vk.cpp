// qmv_vk.cpp - standalone Vulkan (MoltenVK) benchmark of quantized matrix-vector multiply
// (ggml Q4_K / Q8_0 weights, float32 x and y) on the Radeon Pro 5600M. Twin of qmv_metal.swift.
//
//   ./qmv_build.sh
//   VK_ICD_FILENAMES=/usr/local/opt/molten-vk/etc/vulkan/icd.d/MoltenVK_icd.json ./qmv_vk --check
//   VK_ICD_FILENAMES=/usr/local/opt/molten-vk/etc/vulkan/icd.d/MoltenVK_icd.json ./qmv_vk > out.csv
//
// --check : every variant on tiny shapes, every output row compared with a CPU reference
//           (double precision, written straight from the ggml block definitions); exit 1 if any
//           relative error |a-b|/(|b|+1e-3) exceeds 2e-3. No timing.
// default : per shape x format x variant: verify the first 256 rows against the reference on every
//           weight copy, then 3 warm-ups + 20 timed reps. Each rep is ONE command buffer of 10
//           back-to-back dispatches (compute->compute storage barrier between them) bracketed by
//           timestamps; median us PER dispatch is reported. Dispatches cycle over up to 8 distinct
//           weight buffers (1 when a single copy is >= 64 MiB, far beyond the 4 MiB L2). The last
//           timed dispatch's output is verified again.
//
// stdout CSV: fmt,M,K,variant,median_us,gbps,max_rel_err   (gbps = weight bytes / median_us / 1e3)
// stderr    : device, features relied on, progress, verification failures.
#include <vulkan/vulkan.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

constexpr int kWarmup = 3, kTimed = 20, kDispatchesPerCB = 10;
constexpr double kTol = 2e-3;
constexpr VkDeviceSize kPad = 64;  // FAM_C Q8_0 reads one word past an aligned last block
constexpr VkDeviceSize kStagingBytes = 64ull << 20;

void vk_check(VkResult r, const char* what) {
    if (r != VK_SUCCESS) {
        std::fprintf(stderr, "%s failed: VkResult=%d\n", what, (int) r);
        std::exit(1);
    }
}

std::string g_dir;

std::vector<uint32_t> read_spv(const std::string& name) {
    const std::string path = g_dir + name;
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { std::fprintf(stderr, "cannot open %s (run ./qmv_build.sh)\n", path.c_str()); std::exit(1); }
    const size_t n = (size_t) f.tellg();
    std::vector<uint32_t> buf(n / 4);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(buf.data()), (std::streamsize) n);
    return buf;
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t m = v.size() / 2;
    return v.size() % 2 ? v[m] : 0.5 * (v[m - 1] + v[m]);
}

// ---------------- half floats ----------------
uint16_t f32_to_f16(float f) {  // round-to-nearest-even, normal range only (inputs are 0.01..0.1)
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t exp = (int32_t) ((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0 || exp >= 31) { std::fprintf(stderr, "f32_to_f16: out of range\n"); std::exit(1); }
    uint32_t h = sign | ((uint32_t) exp << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return (uint16_t) h;
}
float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1F, mant = h & 0x3FFu;
    uint32_t x;
    if (exp == 0) {
        if (mant == 0) x = sign;
        else { float v = std::ldexp((float) mant, -24); std::memcpy(&x, &v, 4); x |= sign; }
    } else if (exp == 31) {
        x = sign | 0x7F800000u | (mant << 13);
    } else {
        x = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &x, 4);
    return f;
}

// ---------------- deterministic data ----------------
uint64_t splitmix64(uint64_t z) {
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
struct XorShift {
    uint64_t s;
    explicit XorShift(uint64_t seed) : s(splitmix64(seed) | 1) {}
    uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    float unit() { return (float) ((next() >> 40) * (1.0 / 16777216.0)); }  // [0,1)
};

enum Fmt { Q4K = 0, Q80 = 1 };
const char* fmt_name(Fmt f) { return f == Q4K ? "q4_k" : "q8_0"; }
uint32_t block_k(Fmt f) { return f == Q4K ? 256 : 32; }
uint32_t block_bytes(Fmt f) { return f == Q4K ? 144 : 34; }
size_t row_bytes(Fmt f, uint32_t K) { return (size_t) (K / block_k(f)) * block_bytes(f); }

// Bytes of one weight row: xorshift bytes, with each block's f16 d (and dmin) replaced by a value in
// [0.01, 0.1].
void gen_row(Fmt f, uint32_t K, uint32_t copy, uint32_t row, uint8_t* out) {
    XorShift rng(0x51A7A000ull ^ ((uint64_t) f << 56) ^ ((uint64_t) copy << 40) ^ row);
    const size_t n = row_bytes(f, K);
    for (size_t i = 0; i < n; i += 8) {
        const uint64_t v = rng.next();
        std::memcpy(out + i, &v, std::min<size_t>(8, n - i));
    }
    const uint32_t nb = K / block_k(f), bb = block_bytes(f);
    for (uint32_t b = 0; b < nb; ++b) {
        uint8_t* blk = out + (size_t) b * bb;
        const uint16_t d = f32_to_f16(0.01f + 0.09f * rng.unit());
        std::memcpy(blk, &d, 2);
        if (f == Q4K) {
            const uint16_t dmin = f32_to_f16(0.01f + 0.09f * rng.unit());
            std::memcpy(blk + 2, &dmin, 2);
        }
    }
}

std::vector<float> gen_x(uint32_t K) {
    XorShift rng(0xC0FFEEull ^ K);
    std::vector<float> x(K);
    for (auto& v : x) v = 2.0f * rng.unit() - 1.0f;
    return x;
}

// Plain CPU dequantizers, written from the block definitions (not from the shader).
void dequant_q8_0(const uint8_t* blk, double* w) {
    uint16_t dh;
    std::memcpy(&dh, blk, 2);
    const double d = f16_to_f32(dh);
    for (int i = 0; i < 32; ++i) w[i] = d * (double) (int8_t) blk[2 + i];
}
void get_scale_min_k4(int j, const uint8_t* q, int* sc, int* m) {
    if (j < 4) {
        *sc = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}
void dequant_q4_k(const uint8_t* blk, double* w) {
    uint16_t dh, mh;
    std::memcpy(&dh, blk, 2);
    std::memcpy(&mh, blk + 2, 2);
    const double d = f16_to_f32(dh), dmin = f16_to_f32(mh);
    const uint8_t* scales = blk + 4;
    const uint8_t* qs = blk + 16;
    for (int p = 0; p < 4; ++p) {
        int sc0, m0, sc1, m1;
        get_scale_min_k4(2 * p, scales, &sc0, &m0);
        get_scale_min_k4(2 * p + 1, scales, &sc1, &m1);
        for (int l = 0; l < 32; ++l) {
            const uint8_t b = qs[32 * p + l];
            w[64 * p + l] = d * sc0 * (b & 0xF) - dmin * m0;
            w[64 * p + 32 + l] = d * sc1 * (b >> 4) - dmin * m1;
        }
    }
}

// Reference y for rows [0, nrows) of weight copy `copy`.
std::vector<double> reference(Fmt f, uint32_t K, uint32_t copy, uint32_t nrows, const std::vector<float>& x) {
    std::vector<uint8_t> rowb(row_bytes(f, K));
    std::vector<double> w(256);
    std::vector<double> y(nrows);
    const uint32_t bk = block_k(f), nb = K / bk;
    for (uint32_t r = 0; r < nrows; ++r) {
        gen_row(f, K, copy, r, rowb.data());
        double acc = 0.0;
        for (uint32_t b = 0; b < nb; ++b) {
            const uint8_t* blk = rowb.data() + (size_t) b * block_bytes(f);
            if (f == Q4K) dequant_q4_k(blk, w.data()); else dequant_q8_0(blk, w.data());
            for (uint32_t i = 0; i < bk; ++i) acc += w[i] * (double) x[(size_t) b * bk + i];
        }
        y[r] = acc;
    }
    return y;
}

// ---------------- Vulkan plumbing ----------------
struct Ctx {
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t qfi = 0;
    double ts_period_ns = 1.0;
    uint64_t ts_mask = ~0ull;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkQueryPool qpool = VK_NULL_HANDLE;
};

struct Buf {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    void* mapped = nullptr;
    VkDeviceSize size = 0;
};

uint32_t find_memory_type(VkPhysicalDevice phys, uint32_t bits, VkMemoryPropertyFlags want) {
    VkPhysicalDeviceMemoryProperties props;
    vkGetPhysicalDeviceMemoryProperties(phys, &props);
    for (uint32_t i = 0; i < props.memoryTypeCount; ++i)
        if ((bits & (1u << i)) && (props.memoryTypes[i].propertyFlags & want) == want) return i;
    std::fprintf(stderr, "no memory type with flags 0x%x\n", (unsigned) want);
    std::exit(1);
}

Buf make_buffer(const Ctx& c, VkDeviceSize size, VkMemoryPropertyFlags flags) {
    Buf b{};
    b.size = size;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = size;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    vk_check(vkCreateBuffer(c.dev, &bci, nullptr, &b.buf), "vkCreateBuffer");
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(c.dev, b.buf, &req);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = find_memory_type(c.phys, req.memoryTypeBits, flags);
    vk_check(vkAllocateMemory(c.dev, &mai, nullptr, &b.mem), "vkAllocateMemory");
    vk_check(vkBindBufferMemory(c.dev, b.buf, b.mem, 0), "vkBindBufferMemory");
    if (flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)
        vk_check(vkMapMemory(c.dev, b.mem, 0, size, 0, &b.mapped), "vkMapMemory");
    return b;
}
void free_buffer(const Ctx& c, Buf& b) {
    if (b.mapped) vkUnmapMemory(c.dev, b.mem);
    vkDestroyBuffer(c.dev, b.buf, nullptr);
    vkFreeMemory(c.dev, b.mem, nullptr);
    b = Buf{};
}

void begin(const Ctx& c) {
    vk_check(vkResetCommandBuffer(c.cmd, 0), "vkResetCommandBuffer");
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vk_check(vkBeginCommandBuffer(c.cmd, &bi), "vkBeginCommandBuffer");
}
void submit_wait(const Ctx& c) {
    vk_check(vkEndCommandBuffer(c.cmd), "vkEndCommandBuffer");
    vk_check(vkResetFences(c.dev, 1, &c.fence), "vkResetFences");
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &c.cmd;
    vk_check(vkQueueSubmit(c.queue, 1, &si, c.fence), "vkQueueSubmit");
    vk_check(vkWaitForFences(c.dev, 1, &c.fence, VK_TRUE, UINT64_MAX), "vkWaitForFences");
}
double read_ts_us(const Ctx& c) {
    uint64_t ts[2] = {0, 0};
    vk_check(vkGetQueryPoolResults(c.dev, c.qpool, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                                   VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT),
             "vkGetQueryPoolResults");
    const uint64_t d = ((ts[1] & c.ts_mask) - (ts[0] & c.ts_mask)) & c.ts_mask;
    return (double) d * c.ts_period_ns / 1000.0;
}
void barrier(VkCommandBuffer cmd, VkAccessFlags src, VkAccessFlags dst, VkPipelineStageFlags ss,
             VkPipelineStageFlags ds) {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = src;
    mb.dstAccessMask = dst;
    vkCmdPipelineBarrier(cmd, ss, ds, 0, 1, &mb, 0, nullptr, 0, nullptr);
}
void copy_buf(const Ctx& c, VkBuffer src, VkBuffer dst, VkDeviceSize src_off, VkDeviceSize dst_off,
              VkDeviceSize n) {
    VkBufferCopy r{src_off, dst_off, n};
    vkCmdCopyBuffer(c.cmd, src, dst, 1, &r);
}

// ---------------- variants ----------------
enum Fam { FA, FB, FC };
struct Variant {
    std::string name;
    Fam fam;
    bool sg;         // FAM_A: subgroupAdd reduction
    uint32_t wg, r, u;
};
std::vector<Variant> make_variants() {
    std::vector<Variant> v;
    for (uint32_t r : {1u, 2u, 4u})
        for (bool sg : {true, false})
            v.push_back({"A_r" + std::to_string(r) + (sg ? "_sg" : "_sm"), FA, sg, 32, r, 1});
    for (uint32_t wg : {64u, 128u, 256u}) v.push_back({"B_w" + std::to_string(wg), FB, true, wg, 1, 1});
    for (uint32_t wg : {64u, 128u, 256u})
        for (uint32_t u : {1u, 2u})
            v.push_back({"C_w" + std::to_string(wg) + "_u" + std::to_string(u), FC, true, wg, 1, u});
    return v;
}
std::string spv_name(Fmt f, const Variant& v) {
    std::string s = std::string("qmv_") + (f == Q4K ? "q4k_" : "q80_");
    if (v.fam == FA) s += v.sg ? "A_sg" : "A_sm";
    else s += v.fam == FB ? "B" : "C";
    return s + ".spv";
}
bool needs16(Fmt f, const Variant& v) { return v.fam == FA || (v.fam == FB && f == Q80); }
bool needs_sg(const Variant& v) { return v.fam != FA || v.sg; }

struct Features {
    bool sg_arith = false;
    bool sb16 = false;
    uint32_t sg_size = 0;
};

struct Pc { uint32_t M, K, nb; };

struct Runner {
    Ctx c;
    Features feat;
    VkPhysicalDeviceLimits lim{};
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkDescriptorPool dpool = VK_NULL_HANDLE;

    // Returns "" if the variant can run here, else the reason it is skipped.
    std::string unsupported(Fmt f, const Variant& v) const {
        if (needs16(f, v) && !feat.sb16) return "storageBuffer16BitAccess unsupported";
        if (needs_sg(v) && !feat.sg_arith) return "subgroup arithmetic unsupported in compute";
        if (v.fam != FA && feat.sg_size != 32) return "families B/C assume subgroupSize 32";
        return "";
    }

    VkPipeline make_pipeline(Fmt f, const Variant& v) {
        auto spv = read_spv(spv_name(f, v));
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = spv.size() * 4;
        smci.pCode = spv.data();
        VkShaderModule mod;
        vk_check(vkCreateShaderModule(c.dev, &smci, nullptr, &mod), "vkCreateShaderModule");
        const uint32_t spec[3] = {v.wg, v.r, v.u};
        const VkSpecializationMapEntry entries[3] = {{0, 0, 4}, {1, 4, 4}, {2, 8, 4}};
        VkSpecializationInfo si{3, entries, sizeof(spec), spec};
        VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        stage.module = mod;
        stage.pName = "main";
        stage.pSpecializationInfo = &si;
        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.stage = stage;
        cpci.layout = layout;
        VkPipeline p;
        vk_check(vkCreateComputePipelines(c.dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &p),
                 "vkCreateComputePipelines");
        vkDestroyShaderModule(c.dev, mod, nullptr);
        return p;
    }

    // Workgroup grid for M rows: linear id = x + gx*y, folded into 2D past maxComputeWorkGroupCount[0].
    void grid(const Variant& v, uint32_t M, uint32_t* gx, uint32_t* gy) const {
        const uint32_t rows_per_wg = v.fam == FA ? v.r : v.wg / feat.sg_size;
        const uint32_t n = (M + rows_per_wg - 1) / rows_per_wg;
        *gx = std::min(n, lim.maxComputeWorkGroupCount[0]);
        *gy = (n + *gx - 1) / *gx;
        if (*gy > lim.maxComputeWorkGroupCount[1]) { std::fprintf(stderr, "grid too large\n"); std::exit(1); }
    }
};

void init(Runner& rn) {
    Ctx& c = rn.c;
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "qmv_vk";
    app.apiVersion = VK_API_VERSION_1_2;
    const char* inst_exts[] = {"VK_KHR_portability_enumeration"};
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    ici.flags = VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
    ici.enabledExtensionCount = 1;
    ici.ppEnabledExtensionNames = inst_exts;
    VkInstance instance;
    vk_check(vkCreateInstance(&ici, nullptr, &instance), "vkCreateInstance");

    uint32_t n_phys = 0;
    vkEnumeratePhysicalDevices(instance, &n_phys, nullptr);
    std::vector<VkPhysicalDevice> devs(n_phys);
    vkEnumeratePhysicalDevices(instance, &n_phys, devs.data());
    VkPhysicalDeviceProperties props{};
    for (auto p : devs) {
        VkPhysicalDeviceProperties pr;
        vkGetPhysicalDeviceProperties(p, &pr);
        if (pr.vendorID == 0x1002 && c.phys == VK_NULL_HANDLE) { c.phys = p; props = pr; }
    }
    if (c.phys == VK_NULL_HANDLE) { std::fprintf(stderr, "no AMD (vendorID 0x1002) Vulkan device\n"); std::exit(1); }
    rn.lim = props.limits;
    std::fprintf(stderr, "device: %s\n", props.deviceName);
    if (props.limits.timestampPeriod <= 0.0f) { std::fprintf(stderr, "timestamps unsupported\n"); std::exit(1); }
    c.ts_period_ns = props.limits.timestampPeriod;

    // Features this benchmark relies on, queried rather than assumed.
    VkPhysicalDeviceSubgroupProperties sgp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
    VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    p2.pNext = &sgp;
    vkGetPhysicalDeviceProperties2(c.phys, &p2);
    VkPhysicalDevice16BitStorageFeatures f16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    f2.pNext = &f16;
    vkGetPhysicalDeviceFeatures2(c.phys, &f2);
    rn.feat.sg_size = sgp.subgroupSize;
    rn.feat.sg_arith = (sgp.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
                       (sgp.supportedOperations & VK_SUBGROUP_FEATURE_BASIC_BIT) &&
                       (sgp.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT);
    rn.feat.sb16 = f16.storageBuffer16BitAccess == VK_TRUE;
    std::fprintf(stderr,
                 "relying on: subgroupSize=%u, subgroup basic+arithmetic in compute=%s (GL_KHR_shader_subgroup_arithmetic: "
                 "A_*_sg, B_*, C_*), storageBuffer16BitAccess=%s (GL_EXT_shader_16bit_storage: A_*, B_* q8_0); "
                 "no 8-bit storage, no int8/float16 arithmetic\n",
                 sgp.subgroupSize, rn.feat.sg_arith ? "yes" : "NO", rn.feat.sb16 ? "yes" : "NO");
    std::fprintf(stderr, "limits: maxStorageBufferRange=%u maxComputeWorkGroupCount=%u,%u timestampPeriod=%.3f ns\n",
                 props.limits.maxStorageBufferRange, props.limits.maxComputeWorkGroupCount[0],
                 props.limits.maxComputeWorkGroupCount[1], c.ts_period_ns);

    uint32_t n_qf = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(c.phys, &n_qf, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(n_qf);
    vkGetPhysicalDeviceQueueFamilyProperties(c.phys, &n_qf, qfs.data());
    c.qfi = UINT32_MAX;
    for (uint32_t i = 0; i < n_qf; ++i)
        if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && qfs[i].timestampValidBits > 0) { c.qfi = i; break; }
    if (c.qfi == UINT32_MAX) { std::fprintf(stderr, "no compute queue with timestamps\n"); std::exit(1); }
    const uint32_t vbits = qfs[c.qfi].timestampValidBits;
    c.ts_mask = vbits >= 64 ? ~0ull : ((1ull << vbits) - 1);

    float qprio = 1.0f;
    VkDeviceQueueCreateInfo dqci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    dqci.queueFamilyIndex = c.qfi;
    dqci.queueCount = 1;
    dqci.pQueuePriorities = &qprio;
    std::vector<const char*> dev_exts;
    {
        uint32_t n_ext = 0;
        vkEnumerateDeviceExtensionProperties(c.phys, nullptr, &n_ext, nullptr);
        std::vector<VkExtensionProperties> exts(n_ext);
        vkEnumerateDeviceExtensionProperties(c.phys, nullptr, &n_ext, exts.data());
        for (const auto& e : exts)
            if (!std::strcmp(e.extensionName, "VK_KHR_portability_subset")) dev_exts.push_back("VK_KHR_portability_subset");
    }
    VkPhysicalDevice16BitStorageFeatures en16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
    en16.storageBuffer16BitAccess = f16.storageBuffer16BitAccess;
    VkPhysicalDeviceFeatures2 en2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    en2.pNext = &en16;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &en2;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &dqci;
    dci.enabledExtensionCount = (uint32_t) dev_exts.size();
    dci.ppEnabledExtensionNames = dev_exts.data();
    vk_check(vkCreateDevice(c.phys, &dci, nullptr, &c.dev), "vkCreateDevice");
    vkGetDeviceQueue(c.dev, c.qfi, 0, &c.queue);

    VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpi.queueFamilyIndex = c.qfi;
    vk_check(vkCreateCommandPool(c.dev, &cpi, nullptr, &c.pool), "vkCreateCommandPool");
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = c.pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    vk_check(vkAllocateCommandBuffers(c.dev, &cbai, &c.cmd), "vkAllocateCommandBuffers");
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    vk_check(vkCreateFence(c.dev, &fci, nullptr, &c.fence), "vkCreateFence");
    VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpci.queryCount = 2;
    vk_check(vkCreateQueryPool(c.dev, &qpci, nullptr, &c.qpool), "vkCreateQueryPool");

    VkDescriptorSetLayoutBinding b[3]{};
    for (uint32_t i = 0; i < 3; ++i) {
        b[i].binding = i;
        b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        b[i].descriptorCount = 1;
        b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dslci.bindingCount = 3;
    dslci.pBindings = b;
    vk_check(vkCreateDescriptorSetLayout(c.dev, &dslci, nullptr, &rn.dsl), "vkCreateDescriptorSetLayout");
    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Pc)};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &rn.dsl;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    vk_check(vkCreatePipelineLayout(c.dev, &plci, nullptr, &rn.layout), "vkCreatePipelineLayout");
    VkDescriptorPoolSize psz{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3 * 8};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    dpci.maxSets = 8;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &psz;
    vk_check(vkCreateDescriptorPool(c.dev, &dpci, nullptr, &rn.dpool), "vkCreateDescriptorPool");
}

// All GPU state for one (format, shape): weight copies, x, y, readback, descriptor sets, reference.
struct Problem {
    Fmt f;
    uint32_t M, K, nb, ncopies, vrows;
    VkDeviceSize wbytes;
    std::vector<Buf> w;
    Buf x, y, yhost;
    std::vector<VkDescriptorSet> sets;
    std::vector<std::vector<double>> ref;  // per copy, rows [0, vrows)
};

Problem setup(Runner& rn, Fmt f, uint32_t M, uint32_t K, uint32_t ncopies, uint32_t vrows) {
    const Ctx& c = rn.c;
    Problem pb{};
    pb.f = f; pb.M = M; pb.K = K; pb.nb = K / block_k(f); pb.ncopies = ncopies;
    pb.vrows = std::min(vrows, M);
    const size_t rb = row_bytes(f, K);
    pb.wbytes = (VkDeviceSize) rb * M;
    if (pb.wbytes + kPad > rn.lim.maxStorageBufferRange) {
        std::fprintf(stderr, "weights %llu B exceed maxStorageBufferRange\n", (unsigned long long) pb.wbytes);
        std::exit(1);
    }
    const auto x = gen_x(K);
    Buf staging = make_buffer(c, kStagingBytes,
                              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    uint8_t* st = static_cast<uint8_t*>(staging.mapped);
    for (uint32_t cp = 0; cp < ncopies; ++cp) {
        Buf wb = make_buffer(c, pb.wbytes + kPad, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        const uint32_t rows_per_chunk = (uint32_t) ((kStagingBytes - kPad) / rb);
        for (uint32_t r0 = 0; r0 < M; r0 += rows_per_chunk) {
            const uint32_t nr = std::min(rows_per_chunk, M - r0);
            for (uint32_t r = 0; r < nr; ++r) gen_row(f, K, cp, r0 + r, st + (size_t) r * rb);
            size_t n = (size_t) nr * rb;
            if (r0 + nr == M) { std::memset(st + n, 0, kPad); n += kPad; }  // zero the tail pad
            begin(c);
            copy_buf(c, staging.buf, wb.buf, 0, (VkDeviceSize) r0 * rb, n);
            barrier(c.cmd, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            submit_wait(c);
        }
        pb.w.push_back(wb);
    }
    pb.x = make_buffer(c, (VkDeviceSize) K * 4, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    std::memcpy(st, x.data(), (size_t) K * 4);
    begin(c);
    copy_buf(c, staging.buf, pb.x.buf, 0, 0, (VkDeviceSize) K * 4);
    barrier(c.cmd, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    submit_wait(c);
    free_buffer(c, staging);
    pb.y = make_buffer(c, (VkDeviceSize) M * 4, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    pb.yhost = make_buffer(c, (VkDeviceSize) M * 4,
                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);

    for (uint32_t cp = 0; cp < ncopies; ++cp) {
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsai.descriptorPool = rn.dpool;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &rn.dsl;
        VkDescriptorSet ds;
        vk_check(vkAllocateDescriptorSets(c.dev, &dsai, &ds), "vkAllocateDescriptorSets");
        VkDescriptorBufferInfo dbi[3] = {{pb.w[cp].buf, 0, VK_WHOLE_SIZE}, {pb.x.buf, 0, VK_WHOLE_SIZE},
                                         {pb.y.buf, 0, VK_WHOLE_SIZE}};
        VkWriteDescriptorSet wr[3]{};
        for (uint32_t i = 0; i < 3; ++i) {
            wr[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            wr[i].dstSet = ds;
            wr[i].dstBinding = i;
            wr[i].descriptorCount = 1;
            wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            wr[i].pBufferInfo = &dbi[i];
        }
        vkUpdateDescriptorSets(c.dev, 3, wr, 0, nullptr);
        pb.sets.push_back(ds);
        pb.ref.push_back(reference(f, K, cp, pb.vrows, x));
    }
    return pb;
}

void teardown(Runner& rn, Problem& pb) {
    vkDeviceWaitIdle(rn.c.dev);
    vkFreeDescriptorSets(rn.c.dev, rn.dpool, (uint32_t) pb.sets.size(), pb.sets.data());
    for (auto& b : pb.w) free_buffer(rn.c, b);
    free_buffer(rn.c, pb.x);
    free_buffer(rn.c, pb.y);
    free_buffer(rn.c, pb.yhost);
}

void record_dispatch(Runner& rn, const Problem& pb, const Variant& v, VkPipeline p, uint32_t copy) {
    const Pc pc{pb.M, pb.K, pb.nb};
    uint32_t gx, gy;
    rn.grid(v, pb.M, &gx, &gy);
    vkCmdBindPipeline(rn.c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p);
    vkCmdBindDescriptorSets(rn.c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, rn.layout, 0, 1, &pb.sets[copy], 0, nullptr);
    vkCmdPushConstants(rn.c.cmd, rn.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Pc), &pc);
    vkCmdDispatch(rn.c.cmd, gx, gy, 1);
}

// y (device) -> yhost, then max relative error of rows [0, vrows) vs ref[copy]. NaN counts as failure.
double readback_err(const Problem& pb, uint32_t copy, const char* tag, const Variant& v) {
    const float* got = static_cast<const float*>(pb.yhost.mapped);
    double worst = 0.0;
    uint32_t worst_row = 0;
    for (uint32_t r = 0; r < pb.vrows; ++r) {
        const double b = pb.ref[copy][r];
        double e = std::fabs((double) got[r] - b) / (std::fabs(b) + 1e-3);
        if (std::isnan(e)) e = INFINITY;
        if (e > worst) { worst = e; worst_row = r; }
    }
    if (worst > kTol)
        std::fprintf(stderr, "  VERIFY FAIL %s %ux%u %s (%s, copy %u): row %u got %.6g want %.6g rel %.3g\n",
                     fmt_name(pb.f), pb.M, pb.K, v.name.c_str(), tag, copy, worst_row, (double) got[worst_row],
                     pb.ref[copy][worst_row], worst);
    return worst;
}

// Poison y, run one dispatch on `copy`, read back, compare.
double verify_once(Runner& rn, const Problem& pb, const Variant& v, VkPipeline p, uint32_t copy) {
    const Ctx& c = rn.c;
    begin(c);
    vkCmdFillBuffer(c.cmd, pb.y.buf, 0, VK_WHOLE_SIZE, 0x7FC00000u);  // NaN
    barrier(c.cmd, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    record_dispatch(rn, pb, v, p, copy);
    barrier(c.cmd, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT);
    copy_buf(c, pb.y.buf, pb.yhost.buf, 0, 0, (VkDeviceSize) pb.M * 4);
    barrier(c.cmd, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_HOST_BIT);
    submit_wait(c);
    return readback_err(pb, copy, "verify", v);
}

double verify_all_copies(Runner& rn, const Problem& pb, const Variant& v, VkPipeline p) {
    double e = 0.0;
    for (uint32_t cp = 0; cp < pb.ncopies; ++cp) e = std::max(e, verify_once(rn, pb, v, p, cp));
    return e;
}

}  // namespace

int main(int argc, char** argv) {
    {
        std::string self = argv[0];
        const size_t slash = self.rfind('/');
        g_dir = slash == std::string::npos ? "./" : self.substr(0, slash + 1);
    }
    bool check = false;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--check")) check = true;
        else { std::fprintf(stderr, "usage: %s [--check]\n", argv[0]); return 2; }
    }

    Runner rn;
    init(rn);
    const auto variants = make_variants();
    const Fmt fmts[2] = {Q4K, Q80};
    bool all_ok = true;
    int skipped = 0;

    if (check) {
        // 37x512: row count not divisible by any rows-per-workgroup, exercises tail guards.
        const uint32_t shapes[][2] = {{64, 256}, {192, 768}, {37, 512}};
        std::printf("fmt,M,K,variant,max_rel_err,status\n");
        for (Fmt f : fmts) {
            for (const auto& s : shapes) {
                Problem pb = setup(rn, f, s[0], s[1], 2, s[0]);  // 2 copies, every row checked
                for (const auto& v : variants) {
                    const std::string why = rn.unsupported(f, v);
                    if (!why.empty()) {
                        std::printf("%s,%u,%u,%s,,SKIP\n", fmt_name(f), s[0], s[1], v.name.c_str());
                        std::fprintf(stderr, "  SKIP %s %s: %s\n", fmt_name(f), v.name.c_str(), why.c_str());
                        ++skipped;
                        continue;
                    }
                    VkPipeline p = rn.make_pipeline(f, v);
                    const double e = verify_all_copies(rn, pb, v, p);
                    const bool ok = e <= kTol;
                    all_ok = all_ok && ok;
                    std::printf("%s,%u,%u,%s,%.3e,%s\n", fmt_name(f), s[0], s[1], v.name.c_str(), e, ok ? "OK" : "FAIL");
                    std::fflush(stdout);
                    vkDestroyPipeline(rn.c.dev, p, nullptr);
                }
                teardown(rn, pb);
            }
        }
        std::fprintf(stderr, "check: %s%s\n", all_ok ? "ALL PASS" : "FAILURES",
                     skipped ? " (some variants SKIPPED, see above)" : "");
        return all_ok ? 0 : 1;
    }

    const uint32_t shapes[][2] = {{2560, 2560}, {4096, 4096}, {12288, 4096}, {248320, 4096}};
    std::printf("fmt,M,K,variant,median_us,gbps,max_rel_err\n");
    std::fflush(stdout);
    for (Fmt f : fmts) {
        for (const auto& s : shapes) {
            const VkDeviceSize wb = (VkDeviceSize) row_bytes(f, s[1]) * s[0];
            const uint32_t ncopies = wb >= (64ull << 20) ? 1 : 8;
            std::fprintf(stderr, "%s %ux%u: %.1f MiB weights x %u copies\n", fmt_name(f), s[0], s[1],
                         wb / 1048576.0, ncopies);
            Problem pb = setup(rn, f, s[0], s[1], ncopies, 256);
            for (const auto& v : variants) {
                const std::string why = rn.unsupported(f, v);
                if (!why.empty()) {
                    std::fprintf(stderr, "  SKIP %s: %s\n", v.name.c_str(), why.c_str());
                    continue;
                }
                VkPipeline p = rn.make_pipeline(f, v);
                double err = verify_all_copies(rn, pb, v, p);
                std::vector<double> per_dispatch;
                for (int it = 0; it < kWarmup + kTimed; ++it) {
                    const bool last = it == kWarmup + kTimed - 1;
                    const Ctx& c = rn.c;
                    begin(c);
                    if (last) {  // poison so the final readback proves the timed dispatches wrote y
                        vkCmdFillBuffer(c.cmd, pb.y.buf, 0, VK_WHOLE_SIZE, 0x7FC00000u);
                        barrier(c.cmd, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                    }
                    vkCmdResetQueryPool(c.cmd, c.qpool, 0, 2);
                    vkCmdWriteTimestamp(c.cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, c.qpool, 0);
                    for (int d = 0; d < kDispatchesPerCB; ++d) {
                        if (d > 0)
                            barrier(c.cmd, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                        record_dispatch(rn, pb, v, p, (uint32_t) d % pb.ncopies);
                    }
                    vkCmdWriteTimestamp(c.cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, c.qpool, 1);
                    if (last) {  // outside the timed interval
                        barrier(c.cmd, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
                        copy_buf(c, pb.y.buf, pb.yhost.buf, 0, 0, (VkDeviceSize) pb.M * 4);
                        barrier(c.cmd, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT,
                                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT);
                    }
                    submit_wait(c);
                    const double g = read_ts_us(c);
                    if (it >= kWarmup) per_dispatch.push_back(g / kDispatchesPerCB);
                }
                err = std::max(err, readback_err(pb, (kDispatchesPerCB - 1) % pb.ncopies, "timed", v));
                const bool ok = err <= kTol;
                all_ok = all_ok && ok;
                const double med = median(per_dispatch);
                std::printf("%s,%u,%u,%s,%.3f,%.3f,%.3e\n", fmt_name(f), s[0], s[1], v.name.c_str(), med,
                            (double) pb.wbytes / med / 1e3, err);
                std::fflush(stdout);
                if (!ok) std::fprintf(stderr, "  ^ %s FAILED verification: its timing is meaningless\n", v.name.c_str());
                vkDestroyPipeline(rn.c.dev, p, nullptr);
            }
            teardown(rn, pb);
        }
    }
    if (!all_ok) std::fprintf(stderr, "one or more verifications FAILED; numbers are not trustworthy\n");
    return all_ok ? 0 : 1;
}
