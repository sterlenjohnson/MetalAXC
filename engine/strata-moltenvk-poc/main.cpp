// main.cpp - standalone Vulkan/MoltenVK correctness harness for s2_gemv.comp, the GLSL port of
// UnbiasedStrata's src/kernels/cuda/s2_gemv.cu.
//
// Test vectors, CPU reference and tolerance methodology are reproduced from the project's own
// src/kernels/s2_gemv_parity.cpp and include/strata/artifact/dequant.hpp (dequantize_q2_0,
// fp16_to_fp32), so this compares against the same thing the CUDA parity test compares against -
// not a reference invented for this port. n_in/n_out default to the same 2560/640 the original uses
// (real engine shapes), same RNG seed 999, same kScales table (deliberately non-power-of-two so
// rounding/contraction actually gets exercised).
//
// What this validates: that the dequant-and-accumulate math (Strata's Q2_0 format) runs correctly
// through a real Vulkan compute dispatch on this machine's AMD Radeon Pro 5600M via MoltenVK - i.e.
// that this one real Strata GPU kernel has a working, correct Vulkan port. It is a correctness check,
// not a benchmark: buffers are HOST_VISIBLE/HOST_COHERENT and there's a single dispatch, so timings
// here say nothing about throughput.
#include <vulkan/vulkan.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <vector>

namespace {

constexpr int QK = 64;

// ---- reproduced from include/strata/artifact/dequant.hpp (fp16_to_fp32, dequantize_q2_0) ----
float fp16_to_fp32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h >> 15) & 1u;
    uint32_t exp = (h >> 10) & 0x1Fu, man = h & 0x3FFu, f;
    if (exp == 0) {
        if (man == 0) {
            f = sign << 31;
        } else {
            exp = 127 - 15 + 1;
            while (!(man & 0x400u)) { man <<= 1; --exp; }
            man &= 0x3FFu;
            f = (sign << 31) | (exp << 23) | (man << 13);
        }
    } else if (exp == 31) {
        f = (sign << 31) | 0x7F800000u | (man << 13);
    } else {
        f = (sign << 31) | ((exp - 15 + 127) << 23) | (man << 13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

void dequantize_q2_0(const uint8_t* block, float* out) {
    const float d = fp16_to_fp32((uint16_t)(block[0] | (block[1] << 8)));
    const uint8_t* qs = block + 2;
    for (int j = 0; j < 64; ++j) {
        const int byte_index = j / 4;
        const int bit_offset = (j % 4) * 2;
        const int code = (qs[byte_index] >> bit_offset) & 0x03;
        out[j] = (float)(code - 1) * d;
    }
}

// ---- same FP16 test-value table as src/kernels/s2_gemv_parity.cpp ----
const uint16_t kScales[] = {
    0x3C00, 0x3800, 0x3400, 0x3000, 0x2C00, 0x2800, 0x2000,
    0xBC00, 0xB800, 0xB400, 0xB000, 0xAC00, 0x1800, 0x1400,
    0x3E00, 0x3555, 0x3C01, 0x4248, 0x4123, 0x2AAA, 0x4A2B,
    0xBE00, 0xB555, 0xC248, 0x2AAB, 0x4A2C, 0x2AAB};

void vk_check(VkResult r, const char* what) {
    if (r != VK_SUCCESS) {
        std::fprintf(stderr, "%s failed: VkResult=%d\n", what, (int) r);
        std::exit(1);
    }
}

std::vector<uint32_t> read_spv(const char* path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { std::fprintf(stderr, "cannot open %s\n", path); std::exit(1); }
    const size_t n = (size_t) f.tellg();
    std::vector<uint32_t> buf(n / 4);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(buf.data()), (std::streamsize) n);
    return buf;
}

uint32_t find_memory_type(VkPhysicalDevice phys, uint32_t type_bits, VkMemoryPropertyFlags want) {
    VkPhysicalDeviceMemoryProperties props;
    vkGetPhysicalDeviceMemoryProperties(phys, &props);
    for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) && (props.memoryTypes[i].propertyFlags & want) == want) return i;
    }
    std::fprintf(stderr, "no suitable memory type\n");
    std::exit(1);
}

struct Buf {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    void* mapped = nullptr;
    VkDeviceSize size = 0;
};

Buf make_buffer(VkDevice dev, VkPhysicalDevice phys, VkDeviceSize size, VkBufferUsageFlags usage) {
    Buf b{};
    b.size = size;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = size;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    vk_check(vkCreateBuffer(dev, &bci, nullptr, &b.buf), "vkCreateBuffer");

    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(dev, b.buf, &req);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = find_memory_type(phys, req.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    vk_check(vkAllocateMemory(dev, &mai, nullptr, &b.mem), "vkAllocateMemory");
    vk_check(vkBindBufferMemory(dev, b.buf, b.mem, 0), "vkBindBufferMemory");
    vk_check(vkMapMemory(dev, b.mem, 0, size, 0, &b.mapped), "vkMapMemory");
    return b;
}

}  // namespace

int main(int argc, char** argv) {
    long long n_in = 2560, n_out = 640;
    double tol = 1e-5;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--n-in") && i + 1 < argc) n_in = std::atoll(argv[++i]);
        else if (!std::strcmp(argv[i], "--n-out") && i + 1 < argc) n_out = std::atoll(argv[++i]);
        else if (!std::strcmp(argv[i], "--tol") && i + 1 < argc) tol = std::atof(argv[++i]);
    }
    if (n_in % QK != 0) { std::fprintf(stderr, "--n-in must be a multiple of %d\n", QK); return 2; }
    const long long nb = n_in / QK;

    // ---- build test data exactly as src/kernels/s2_gemv_parity.cpp does ----
    std::mt19937 rng(999);
    const int n_scales = (int) (sizeof(kScales) / sizeof(kScales[0]));

    std::vector<uint16_t> x((size_t) n_in);
    for (long long i = 0; i < n_in; ++i) x[(size_t) i] = kScales[rng() % n_scales];

    std::vector<uint8_t> codes((size_t) n_out * nb * 16);
    std::vector<float> scales((size_t) n_out * nb);
    for (auto& c : codes) c = (uint8_t) (rng() & 0xFF);
    for (auto& s : scales) s = fp16_to_fp32(kScales[rng() % n_scales]);

    // ---- CPU reference: same reconstruction + accumulation order as the CUDA parity test ----
    std::vector<float> ref((size_t) n_out, 0.0f);
    {
        std::vector<uint8_t> raw(18);
        std::vector<float> dec(QK);
        for (long long o = 0; o < n_out; ++o) {
            float acc = 0.0f;
            for (long long b = 0; b < nb; ++b) {
                const float d = scales[(size_t) (o * nb + b)];
                uint16_t d_bits = 0x3C00;
                for (uint16_t c : kScales) if (fp16_to_fp32(c) == d) { d_bits = c; break; }
                raw[0] = (uint8_t) (d_bits & 0xFF);
                raw[1] = (uint8_t) (d_bits >> 8);
                std::memcpy(&raw[2], &codes[(size_t) ((o * nb + b) * 16)], 16);
                dequantize_q2_0(raw.data(), dec.data());
                for (int j = 0; j < QK; ++j) acc += dec[(size_t) j] * fp16_to_fp32(x[(size_t) (b * QK + j)]);
            }
            ref[(size_t) o] = acc;
        }
    }
    double lo = ref[0], hi = ref[0];
    for (float v : ref) { lo = std::fmin(lo, v); hi = std::fmax(hi, v); }
    std::printf("CPU reference: n_in=%lld n_out=%lld, spread [%.4g, %.4g]\n", n_in, n_out, lo, hi);

    // ================= Vulkan =================
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "s2_gemv_poc";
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
    std::vector<VkPhysicalDevice> phys_devs(n_phys);
    vkEnumeratePhysicalDevices(instance, &n_phys, phys_devs.data());

    VkPhysicalDevice phys = VK_NULL_HANDLE;
    for (auto p : phys_devs) {
        VkPhysicalDeviceProperties pr;
        vkGetPhysicalDeviceProperties(p, &pr);
        std::printf("Vulkan device: %s\n", pr.deviceName);
        if (std::strstr(pr.deviceName, "AMD") || std::strstr(pr.deviceName, "Radeon")) phys = p;
    }
    if (phys == VK_NULL_HANDLE && n_phys > 0) phys = phys_devs[0];
    if (phys == VK_NULL_HANDLE) { std::fprintf(stderr, "no Vulkan device found\n"); return 1; }

    VkPhysicalDeviceProperties chosen_props;
    vkGetPhysicalDeviceProperties(phys, &chosen_props);
    std::printf("Using: %s\n", chosen_props.deviceName);

    uint32_t n_qf = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &n_qf, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(n_qf);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &n_qf, qfs.data());
    uint32_t qfi = UINT32_MAX;
    for (uint32_t i = 0; i < n_qf; ++i) if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfi = i; break; }
    if (qfi == UINT32_MAX) { std::fprintf(stderr, "no compute queue family\n"); return 1; }

    float qprio = 1.0f;
    VkDeviceQueueCreateInfo dqci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    dqci.queueFamilyIndex = qfi;
    dqci.queueCount = 1;
    dqci.pQueuePriorities = &qprio;

    std::vector<const char*> dev_exts = {"VK_KHR_16bit_storage", "VK_KHR_shader_float16_int8"};
    {
        uint32_t n_ext = 0;
        vkEnumerateDeviceExtensionProperties(phys, nullptr, &n_ext, nullptr);
        std::vector<VkExtensionProperties> exts(n_ext);
        vkEnumerateDeviceExtensionProperties(phys, nullptr, &n_ext, exts.data());
        for (const auto& e : exts) {
            if (!std::strcmp(e.extensionName, "VK_KHR_portability_subset")) {
                dev_exts.push_back("VK_KHR_portability_subset"); // required by MoltenVK when offered
            }
        }
    }
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &dqci;
    dci.enabledExtensionCount = (uint32_t) dev_exts.size();
    dci.ppEnabledExtensionNames = dev_exts.data();

    VkPhysicalDevice16BitStorageFeatures f16storage{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
    f16storage.storageBuffer16BitAccess = VK_TRUE;
    VkPhysicalDeviceShaderFloat16Int8Features f16arith{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
    f16arith.shaderFloat16 = VK_TRUE;
    f16arith.pNext = &f16storage;
    dci.pNext = &f16arith;

    VkDevice dev;
    vk_check(vkCreateDevice(phys, &dci, nullptr, &dev), "vkCreateDevice");
    VkQueue queue;
    vkGetDeviceQueue(dev, qfi, 0, &queue);

    // ---- buffers ----
    Buf x_buf = make_buffer(dev, phys, x.size() * sizeof(uint16_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    Buf codes_buf = make_buffer(dev, phys, codes.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    Buf scales_buf = make_buffer(dev, phys, scales.size() * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    Buf y_buf = make_buffer(dev, phys, (size_t) n_out * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);

    std::memcpy(x_buf.mapped, x.data(), x.size() * sizeof(uint16_t));
    std::memcpy(codes_buf.mapped, codes.data(), codes.size());
    std::memcpy(scales_buf.mapped, scales.data(), scales.size() * sizeof(float));
    std::memset(y_buf.mapped, 0, (size_t) n_out * sizeof(float));

    // ---- descriptor set layout: 4 storage buffers ----
    VkDescriptorSetLayoutBinding bindings[4]{};
    for (int i = 0; i < 4; ++i) {
        bindings[i].binding = (uint32_t) i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dslci.bindingCount = 4;
    dslci.pBindings = bindings;
    VkDescriptorSetLayout dsl;
    vk_check(vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &dsl), "vkCreateDescriptorSetLayout");

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = 2 * sizeof(uint32_t);

    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &dsl;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    VkPipelineLayout pipe_layout;
    vk_check(vkCreatePipelineLayout(dev, &plci, nullptr, &pipe_layout), "vkCreatePipelineLayout");

    auto spv = read_spv("s2_gemv.spv");
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = spv.size() * 4;
    smci.pCode = spv.data();
    VkShaderModule shader;
    vk_check(vkCreateShaderModule(dev, &smci, nullptr, &shader), "vkCreateShaderModule");

    VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stage.module = shader;
    stage.pName = "main";

    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpci.stage = stage;
    cpci.layout = pipe_layout;
    VkPipeline pipeline;
    vk_check(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipeline), "vkCreateComputePipelines");

    VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 1;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &pool_size;
    VkDescriptorPool dpool;
    vk_check(vkCreateDescriptorPool(dev, &dpci, nullptr, &dpool), "vkCreateDescriptorPool");

    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = dpool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &dsl;
    VkDescriptorSet dset;
    vk_check(vkAllocateDescriptorSets(dev, &dsai, &dset), "vkAllocateDescriptorSets");

    Buf* bufs[4] = {&x_buf, &codes_buf, &scales_buf, &y_buf};
    VkDescriptorBufferInfo dbis[4]{};
    VkWriteDescriptorSet writes[4]{};
    for (int i = 0; i < 4; ++i) {
        dbis[i] = {bufs[i]->buf, 0, bufs[i]->size};
        writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        writes[i].dstSet = dset;
        writes[i].dstBinding = (uint32_t) i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &dbis[i];
    }
    vkUpdateDescriptorSets(dev, 4, writes, 0, nullptr);

    // ---- command buffer: dispatch and submit ----
    VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpi.queueFamilyIndex = qfi;
    VkCommandPool cmd_pool;
    vk_check(vkCreateCommandPool(dev, &cpi, nullptr, &cmd_pool), "vkCreateCommandPool");

    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = cmd_pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cmd;
    vk_check(vkAllocateCommandBuffers(dev, &cbai, &cmd), "vkAllocateCommandBuffers");

    VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vk_check(vkBeginCommandBuffer(cmd, &cbbi), "vkBeginCommandBuffer");

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout, 0, 1, &dset, 0, nullptr);
    uint32_t pc_data[2] = {(uint32_t) n_in, (uint32_t) n_out};
    vkCmdPushConstants(cmd, pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_data), pc_data);
    const uint32_t groups = (uint32_t) ((n_out + 127) / 128);
    vkCmdDispatch(cmd, groups, 1, 1);

    vk_check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer");

    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    vk_check(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE), "vkQueueSubmit");
    vk_check(vkQueueWaitIdle(queue), "vkQueueWaitIdle");

    // ---- compare ----
    std::vector<float> got((size_t) n_out);
    std::memcpy(got.data(), y_buf.mapped, got.size() * sizeof(float));

    long long bad = 0, first_bad = -1;
    double worst = 0.0;
    for (long long o = 0; o < n_out; ++o) {
        const double a = ref[(size_t) o], b = got[(size_t) o];
        const double denom = std::fabs(a) > 1e-30 ? std::fabs(a) : 1e-30;
        const double rel = std::fabs(a - b) / denom;
        if (rel > worst) worst = rel;
        if (!(rel <= tol)) { if (first_bad < 0) first_bad = o; ++bad; }
    }

    std::printf("s2_gemv (Vulkan/MoltenVK port): n_in %lld, n_out %lld, %lld rows over tolerance, "
                "worst rel %.3e (tol %.1e)\n", n_in, n_out, bad, worst, tol);
    int rc = 0;
    if (bad) {
        std::printf("  first bad row %lld: ref %.9g got %.9g\n", first_bad, (double) ref[(size_t) first_bad],
                    (double) got[(size_t) first_bad]);
        rc = 1;
    } else {
        std::printf("  PASS: Vulkan dispatch on %s agrees with the CPU reference (Strata's own "
                    "dequant_q2_0 + fp16_to_fp32, same accumulation order as the CUDA kernel)\n",
                    chosen_props.deviceName);
    }

    // (cleanup intentionally skipped: single-shot CLI tool, process exit reclaims everything)
    return rc;
}
