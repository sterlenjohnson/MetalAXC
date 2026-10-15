// vk_bw.cpp - standalone Vulkan (MoltenVK) compute bandwidth / dispatch-overhead probe for the
// Radeon Pro 5600M. Output format is shared with the native Metal twin (metal_bw.swift):
//
//   test,wg,u,median_us,gbps                         (test = stream)
//   test,barrier,median_total_us,us_per_dispatch     (test = dispatch)
//
// CSV goes to stdout only; device name, verification and diagnostics go to stderr.
//
// Run (from this directory, after ./build.sh):
//   VK_ICD_FILENAMES=/usr/local/opt/molten-vk/etc/vulkan/icd.d/MoltenVK_icd.json ./vk_bw
//
// Test 1 (stream): 1 GiB DEVICE_LOCAL buffer of uvec4, filled on the GPU with pat(i). Kernel
// grid-strides over it with U loads in flight per thread, XOR-accumulates, writes out[tid].
// numGroups = 1024; WG in {32,64,128,256}, U in {1,2,4,8}; 3 warm-up + 20 timed dispatches, one
// dispatch per submit, GPU time from TOP_OF_PIPE/BOTTOM_OF_PIPE timestamps, median reported.
// Every out[tid] is checked against a CPU-computed reference so the loads provably happened.
//
// Test 2 (dispatch): one command buffer of 1000 dispatches of a 1x32 trivial kernel, with and
// without a COMPUTE->COMPUTE memory barrier between consecutive dispatches; timestamps around the
// whole sequence; 5 repetitions, median.
#include <vulkan/vulkan.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kNumGroups = 1024;
constexpr uint32_t kN = 67108864u;                 // uvec4 elements -> 1 GiB
constexpr VkDeviceSize kBytes = (VkDeviceSize) kN * 16;
constexpr uint32_t kMaxWG = 256;
constexpr int kWarmup = 3, kTimed = 20;
constexpr int kDispatches = 1000, kDispatchReps = 5;

void vk_check(VkResult r, const char* what) {
    if (r != VK_SUCCESS) {
        std::fprintf(stderr, "%s failed: VkResult=%d\n", what, (int) r);
        std::exit(1);
    }
}

std::string g_dir;  // directory of the executable, to locate the .spv files

std::vector<uint32_t> read_spv(const char* name) {
    const std::string path = g_dir + name;
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { std::fprintf(stderr, "cannot open %s\n", path.c_str()); std::exit(1); }
    const size_t n = (size_t) f.tellg();
    std::vector<uint32_t> buf(n / 4);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(buf.data()), (std::streamsize) n);
    return buf;
}

// Must match pat() in vk_bw.comp (MODE_FILL). Returns the x^y^z^w fold of pat(i).
inline uint32_t pat_fold(uint32_t i) {
    const uint32_t x = i * 2654435761u;
    return x ^ (x ^ (i >> 3)) ^ (~i) ^ (i * 40503u + 12345u);
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t m = v.size() / 2;
    return v.size() % 2 ? v[m] : 0.5 * (v[m - 1] + v[m]);
}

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

uint32_t find_memory_type(VkPhysicalDevice phys, uint32_t bits, VkMemoryPropertyFlags want) {
    VkPhysicalDeviceMemoryProperties props;
    vkGetPhysicalDeviceMemoryProperties(phys, &props);
    for (uint32_t i = 0; i < props.memoryTypeCount; ++i)
        if ((bits & (1u << i)) && (props.memoryTypes[i].propertyFlags & want) == want) return i;
    std::fprintf(stderr, "no memory type with flags 0x%x\n", (unsigned) want);
    std::exit(1);
}

struct Buf {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    void* mapped = nullptr;
    VkDeviceSize size = 0;
};

Buf make_buffer(const Ctx& c, VkDeviceSize size, VkMemoryPropertyFlags flags) {
    Buf b{};
    b.size = size;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = size;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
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

VkPipeline make_pipeline(const Ctx& c, VkPipelineLayout layout, VkShaderModule mod, uint32_t wg,
                         uint32_t u) {
    const uint32_t spec_data[2] = {wg, u};
    const VkSpecializationMapEntry entries[2] = {{0, 0, 4}, {1, 4, 4}};
    VkSpecializationInfo si{};
    si.mapEntryCount = 2;
    si.pMapEntries = entries;
    si.dataSize = sizeof(spec_data);
    si.pData = spec_data;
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
    return p;
}

VkShaderModule make_module(const Ctx& c, const char* name) {
    auto spv = read_spv(name);
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = spv.size() * 4;
    smci.pCode = spv.data();
    VkShaderModule m;
    vk_check(vkCreateShaderModule(c.dev, &smci, nullptr, &m), "vkCreateShaderModule");
    return m;
}

void begin(const Ctx& c) {
    vk_check(vkResetCommandBuffer(c.cmd, 0), "vkResetCommandBuffer");
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vk_check(vkBeginCommandBuffer(c.cmd, &bi), "vkBeginCommandBuffer");
}

// Ends, submits, waits. Returns host wall-clock microseconds for submit..fence signalled.
double submit_wait(const Ctx& c) {
    vk_check(vkEndCommandBuffer(c.cmd), "vkEndCommandBuffer");
    vk_check(vkResetFences(c.dev, 1, &c.fence), "vkResetFences");
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &c.cmd;
    const auto t0 = std::chrono::steady_clock::now();
    vk_check(vkQueueSubmit(c.queue, 1, &si, c.fence), "vkQueueSubmit");
    vk_check(vkWaitForFences(c.dev, 1, &c.fence, VK_TRUE, UINT64_MAX), "vkWaitForFences");
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::micro>(t1 - t0).count();
}

// GPU microseconds between query 0 and query 1.
double read_ts_us(const Ctx& c) {
    uint64_t ts[2] = {0, 0};
    vk_check(vkGetQueryPoolResults(c.dev, c.qpool, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                                   VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT),
             "vkGetQueryPoolResults");
    const uint64_t a = ts[0] & c.ts_mask, b = ts[1] & c.ts_mask;
    const uint64_t d = (b - a) & c.ts_mask;  // tolerate wrap within valid bits
    return (double) d * c.ts_period_ns / 1000.0;
}

void memory_barrier(VkCommandBuffer cmd, VkAccessFlags src, VkAccessFlags dst,
                    VkPipelineStageFlags src_stage, VkPipelineStageFlags dst_stage) {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = src;
    mb.dstAccessMask = dst;
    vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 1, &mb, 0, nullptr, 0, nullptr);
}

}  // namespace

int main(int argc, char** argv) {
    {
        std::string self = argv[0];
        const size_t slash = self.rfind('/');
        g_dir = slash == std::string::npos ? "./" : self.substr(0, slash + 1);
    }
    (void) argc;

    // ---------------- instance / device (patterns from strata-moltenvk-poc/main.cpp) -----------
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "vk_bw";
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

    Ctx c;
    VkPhysicalDeviceProperties props{};
    for (auto p : phys_devs) {
        VkPhysicalDeviceProperties pr;
        vkGetPhysicalDeviceProperties(p, &pr);
        if (pr.vendorID == 0x1002 && c.phys == VK_NULL_HANDLE) { c.phys = p; props = pr; }
    }
    if (c.phys == VK_NULL_HANDLE) {
        std::fprintf(stderr, "no AMD (vendorID 0x1002) Vulkan device found\n");
        return 1;
    }
    std::fprintf(stderr, "device: %s\n", props.deviceName);

    if (props.limits.timestampPeriod <= 0.0f) {
        std::fprintf(stderr, "device reports timestampPeriod 0: timestamps unsupported\n");
        return 1;
    }
    c.ts_period_ns = props.limits.timestampPeriod;
    if (props.limits.maxStorageBufferRange < kBytes) {
        std::fprintf(stderr, "maxStorageBufferRange %u < 1 GiB\n", props.limits.maxStorageBufferRange);
        return 1;
    }
    if (props.limits.maxComputeWorkGroupSize[0] < kMaxWG ||
        props.limits.maxComputeWorkGroupInvocations < kMaxWG) {
        std::fprintf(stderr, "device max workgroup size < %u\n", kMaxWG);
        return 1;
    }

    uint32_t n_qf = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(c.phys, &n_qf, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(n_qf);
    vkGetPhysicalDeviceQueueFamilyProperties(c.phys, &n_qf, qfs.data());
    c.qfi = UINT32_MAX;
    for (uint32_t i = 0; i < n_qf; ++i)
        if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && qfs[i].timestampValidBits > 0) {
            c.qfi = i;
            break;
        }
    if (c.qfi == UINT32_MAX) {
        std::fprintf(stderr, "no compute queue family with timestamp support\n");
        return 1;
    }
    const uint32_t vbits = qfs[c.qfi].timestampValidBits;
    c.ts_mask = vbits >= 64 ? ~0ull : ((1ull << vbits) - 1);
    std::fprintf(stderr, "timestampPeriod %.4f ns, validBits %u\n", c.ts_period_ns, vbits);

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
            if (!std::strcmp(e.extensionName, "VK_KHR_portability_subset"))
                dev_exts.push_back("VK_KHR_portability_subset");  // required by MoltenVK when offered
    }
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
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

    // ---------------- buffers, descriptors, pipelines ----------------
    const uint32_t out_elems = kNumGroups * kMaxWG;
    Buf data = make_buffer(c, kBytes, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    Buf out = make_buffer(c, (VkDeviceSize) out_elems * 4,
                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);

    VkDescriptorSetLayoutBinding bindings[2]{};
    for (uint32_t i = 0; i < 2; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dslci.bindingCount = 2;
    dslci.pBindings = bindings;
    VkDescriptorSetLayout dsl;
    vk_check(vkCreateDescriptorSetLayout(c.dev, &dslci, nullptr, &dsl), "vkCreateDescriptorSetLayout");

    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(uint32_t)};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &dsl;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    VkPipelineLayout layout;
    vk_check(vkCreatePipelineLayout(c.dev, &plci, nullptr, &layout), "vkCreatePipelineLayout");

    VkDescriptorPoolSize psz{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 1;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &psz;
    VkDescriptorPool dpool;
    vk_check(vkCreateDescriptorPool(c.dev, &dpci, nullptr, &dpool), "vkCreateDescriptorPool");
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = dpool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &dsl;
    VkDescriptorSet dset;
    vk_check(vkAllocateDescriptorSets(c.dev, &dsai, &dset), "vkAllocateDescriptorSets");
    VkDescriptorBufferInfo dbi[2] = {{data.buf, 0, VK_WHOLE_SIZE}, {out.buf, 0, VK_WHOLE_SIZE}};
    VkWriteDescriptorSet w[2]{};
    for (uint32_t i = 0; i < 2; ++i) {
        w[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w[i].dstSet = dset;
        w[i].dstBinding = i;
        w[i].descriptorCount = 1;
        w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w[i].pBufferInfo = &dbi[i];
    }
    vkUpdateDescriptorSets(c.dev, 2, w, 0, nullptr);

    VkShaderModule m_stream = make_module(c, "vk_bw_stream.spv");
    VkShaderModule m_fill = make_module(c, "vk_bw_fill.spv");
    VkShaderModule m_triv = make_module(c, "vk_bw_trivial.spv");

    const uint32_t n = kN;

    // ---------------- fill the 1 GiB buffer with pat(i) ----------------
    {
        VkPipeline p_fill = make_pipeline(c, layout, m_fill, 256, 1);
        begin(c);
        vkCmdBindPipeline(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_fill);
        vkCmdBindDescriptorSets(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &dset, 0, nullptr);
        vkCmdPushConstants(c.cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &n);
        vkCmdDispatch(c.cmd, kNumGroups, 1, 1);
        // Make the fill visible to the stream dispatches in later submissions.
        memory_barrier(c.cmd, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        submit_wait(c);
        vkDestroyPipeline(c.dev, p_fill, nullptr);
    }

    // CPU reference for out[tid]: XOR of pat_fold(j) over j = tid, tid+T, ... < n. Depends only on
    // T (i.e. WG), not on U.
    auto verify = [&](uint32_t wg) -> bool {
        const uint32_t T = kNumGroups * wg;
        const uint32_t* got = static_cast<const uint32_t*>(out.mapped);
        for (uint32_t tid = 0; tid < T; ++tid) {
            uint32_t e = 0;
            for (uint32_t j = tid; j < n; j += T) e ^= pat_fold(j);
            if (got[tid] != e) {
                std::fprintf(stderr, "VERIFY FAIL wg=%u tid=%u got 0x%08x want 0x%08x\n", wg, tid,
                             got[tid], e);
                return false;
            }
        }
        return true;
    };

    // ---------------- test 1: stream ----------------
    bool all_ok = true;
    std::printf("test,wg,u,median_us,gbps\n");
    std::fflush(stdout);
    const uint32_t wgs[] = {32, 64, 128, 256};
    const uint32_t us[] = {1, 2, 4, 8};
    for (uint32_t wg : wgs) {
        for (uint32_t u : us) {
            VkPipeline p = make_pipeline(c, layout, m_stream, wg, u);
            std::vector<double> gpu_us, host_us;
            for (int it = 0; it < kWarmup + kTimed; ++it) {
                // Poison out so a kernel that silently does nothing cannot pass verification.
                if (it == kWarmup + kTimed - 1) std::memset(out.mapped, 0xCD, (size_t) out_elems * 4);
                begin(c);
                vkCmdResetQueryPool(c.cmd, c.qpool, 0, 2);
                vkCmdBindPipeline(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p);
                vkCmdBindDescriptorSets(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &dset, 0,
                                        nullptr);
                vkCmdPushConstants(c.cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &n);
                vkCmdWriteTimestamp(c.cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, c.qpool, 0);
                vkCmdDispatch(c.cmd, kNumGroups, 1, 1);
                vkCmdWriteTimestamp(c.cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, c.qpool, 1);
                // After the closing timestamp, so outside the timed interval: out[] -> host.
                memory_barrier(c.cmd, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT,
                               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT);
                const double h = submit_wait(c);
                const double g = read_ts_us(c);
                if (it >= kWarmup) { gpu_us.push_back(g); host_us.push_back(h); }
            }
            const bool ok = verify(wg);
            all_ok = all_ok && ok;
            const double med = median(gpu_us);
            const double gbps = (double) kBytes / (med * 1e-6) / 1e9;
            std::printf("stream,%u,%u,%.3f,%.3f\n", wg, u, med, gbps);
            std::fflush(stdout);
            std::fprintf(stderr, "  stream wg=%u u=%u: gpu median %.1f us, host submit->fence median %.1f us%s\n",
                         wg, u, med, median(host_us), ok ? "" : "  [VERIFY FAILED]");
            vkDestroyPipeline(c.dev, p, nullptr);
        }
    }

    // ---------------- test 2: dispatch overhead ----------------
    std::printf("test,barrier,median_total_us,us_per_dispatch\n");
    std::fflush(stdout);
    {
        VkPipeline p = make_pipeline(c, layout, m_triv, 32, 1);
        for (int barrier = 1; barrier >= 0; --barrier) {
            std::vector<double> totals;
            for (int rep = 0; rep < 1 + kDispatchReps; ++rep) {  // rep 0 is a warm-up
                begin(c);
                vkCmdResetQueryPool(c.cmd, c.qpool, 0, 2);
                vkCmdBindPipeline(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p);
                vkCmdBindDescriptorSets(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &dset, 0,
                                        nullptr);
                vkCmdPushConstants(c.cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &n);
                vkCmdWriteTimestamp(c.cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, c.qpool, 0);
                for (int d = 0; d < kDispatches; ++d) {
                    if (barrier && d > 0)
                        memory_barrier(c.cmd, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                       VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                    vkCmdDispatch(c.cmd, 1, 1, 1);
                }
                vkCmdWriteTimestamp(c.cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, c.qpool, 1);
                // After the closing timestamp, so outside the timed interval: out[] -> host.
                memory_barrier(c.cmd, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT,
                               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT);
                const double h = submit_wait(c);
                const double g = read_ts_us(c);
                if (rep > 0) totals.push_back(g);
                if (rep > 0)
                    std::fprintf(stderr, "  dispatch barrier=%d rep %d: gpu %.1f us, host %.1f us\n",
                                 barrier, rep, g, h);
            }
            const double med = median(totals);
            std::printf("dispatch,%d,%.3f,%.4f\n", barrier, med, med / kDispatches);
            std::fflush(stdout);
        }
        if (static_cast<const uint32_t*>(out.mapped)[0] != n) {
            std::fprintf(stderr, "VERIFY FAIL trivial kernel did not write out[0]\n");
            all_ok = false;
        }
    }

    if (!all_ok) std::fprintf(stderr, "one or more verifications FAILED; numbers are not trustworthy\n");
    // (cleanup intentionally skipped: single-shot CLI tool, process exit reclaims everything)
    return all_ok ? 0 : 1;
}
