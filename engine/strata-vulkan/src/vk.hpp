// vk.hpp - the small Vulkan compute harness the Strata port needs: device selection gated on the
// capabilities the kernels actually require, storage buffers, descriptor sets, and one compute
// pipeline per shader.
//
// The gate is the point.  The MMVQ kernels carry CUDA's warp=32 semantics (subgroupMax over the
// Q8_1 block, subgroupAdd in the row reduction), so a device that cannot pin a 32-wide subgroup for
// compute is refused rather than silently wrong; and the integer dot product property is reported,
// because on this project's target that property is the difference between a hardware dp4a and an
// emulated one (CUDA_TO_VULKAN_RESEARCH.md section 3).
#pragma once

#include <vulkan/vulkan.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace svk {

inline void check(VkResult r, const char* what) {
    if (r != VK_SUCCESS) {
        throw std::runtime_error(std::string(what) + " failed: VkResult " + std::to_string((int) r));
    }
}

struct Capabilities {
    std::string name;
    uint32_t vendor_id = 0;
    uint32_t driver_version = 0;
    uint32_t api_version = 0;
    uint32_t subgroup_size = 0;
    uint32_t min_subgroup_size = 0;
    uint32_t max_subgroup_size = 0;
    bool subgroup_size_control = false;
    bool required_subgroup_size_compute = false;
    bool integer_dot_product = false;
    bool dot4x8_accelerated = false;
    bool dot4x8_unsigned_accelerated = false;
    bool storage8 = false;
    bool storage16 = false;
};

struct Pipeline {
    VkPipeline pipe = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    uint32_t bindings = 0;
    bool ready = false;
};

class Ctx {
public:
    explicit Ctx(bool verbose) {
        create_instance();
        pick_device(verbose);
        create_device();
    }

    ~Ctx() {
        if (device_ != VK_NULL_HANDLE) {
            vkDeviceWaitIdle(device_);
            if (pool_) {
                vkDestroyCommandPool(device_, pool_, nullptr);
            }
            if (desc_pool_) {
                vkDestroyDescriptorPool(device_, desc_pool_, nullptr);
            }
            for (auto& p : pipelines_) {
                if (p.second.pipe) {
                    vkDestroyPipeline(device_, p.second.pipe, nullptr);
                }
                if (p.second.layout) {
                    vkDestroyPipelineLayout(device_, p.second.layout, nullptr);
                }
            }
            for (auto& e : set_layouts_) {
                vkDestroyDescriptorSetLayout(device_, e, nullptr);
            }
            for (auto& e : buffers_) {
                vkDestroyBuffer(device_, e.first, nullptr);
                vkFreeMemory(device_, e.second, nullptr);
            }
            vkDestroyDevice(device_, nullptr);
        }
        if (instance_ != VK_NULL_HANDLE) {
            vkDestroyInstance(instance_, nullptr);
        }
    }

    Ctx(const Ctx&) = delete;
    Ctx& operator=(const Ctx&) = delete;

    // ---- buffers -------------------------------------------------------------------------------
    VkBuffer make_buffer(VkDeviceSize bytes, bool device_local) {
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = bytes;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                    VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VkBuffer buf = VK_NULL_HANDLE;
        check(vkCreateBuffer(device_, &bci, nullptr, &buf), "vkCreateBuffer");

        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device_, buf, &req);
        const VkMemoryPropertyFlags want =
            device_local ? VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
                         : (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = find_memory(req.memoryTypeBits, want);
        VkDeviceMemory mem = VK_NULL_HANDLE;
        check(vkAllocateMemory(device_, &mai, nullptr, &mem), "vkAllocateMemory");
        check(vkBindBufferMemory(device_, buf, mem, 0), "vkBindBufferMemory");
        buffers_.push_back({buf, mem});
        return buf;
    }

    void* map(VkBuffer b) {
        void* p = nullptr;
        check(vkMapMemory(device_, mem_for(b), 0, VK_WHOLE_SIZE, 0, &p), "vkMapMemory");
        return p;
    }

    void unmap(VkBuffer b) { vkUnmapMemory(device_, mem_for(b)); }

    // Host-visible buffer filled directly (the --gtt case: weights in GTT, not VRAM).
    VkBuffer make_host_buffer(const void* src, VkDeviceSize bytes) {
        VkBuffer b = make_buffer(bytes, false);
        std::memcpy(map(b), src, (size_t) bytes);
        unmap(b);
        return b;
    }

    // Device-local buffer filled through a staging buffer.
    VkBuffer make_device_buffer(const void* src, VkDeviceSize bytes) {
        VkBuffer staging = make_buffer(bytes, false);
        std::memcpy(map(staging), src, (size_t) bytes);
        unmap(staging);
        VkBuffer dst = make_buffer(bytes, true);
        VkCommandBuffer cmd = begin_one_shot();
        VkBufferCopy region{};
        region.size = bytes;
        vkCmdCopyBuffer(cmd, staging, dst, 1, &region);
        end_one_shot(cmd);
        return dst;
    }

    std::vector<uint8_t> read_back(VkBuffer src, VkDeviceSize bytes) {
        VkBuffer staging = make_buffer(bytes, false);
        VkCommandBuffer cmd = begin_one_shot();
        VkBufferCopy region{};
        region.size = bytes;
        vkCmdCopyBuffer(cmd, src, staging, 1, &region);
        end_one_shot(cmd);
        std::vector<uint8_t> out((size_t) bytes);
        std::memcpy(out.data(), map(staging), (size_t) bytes);
        unmap(staging);
        return out;
    }

    // ---- pipelines -----------------------------------------------------------------------------
    // Returns by value: Pipeline is nothing but Vulkan handles, and the context keeps the owning list
    // for destruction.  A reference would dangle as soon as the next make_pipeline reallocates.
    Pipeline make_pipeline(const std::string& name, const std::string& spv_path, uint32_t push_bytes,
                           uint32_t bindings, bool pin_subgroup_32) {
        const std::vector<char> code = read_file(spv_path);
        VkShaderModuleCreateInfo smci{};
        smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smci.codeSize = code.size();
        smci.pCode = reinterpret_cast<const uint32_t*>(code.data());
        VkShaderModule mod = VK_NULL_HANDLE;
        check(vkCreateShaderModule(device_, &smci, nullptr, &mod), "vkCreateShaderModule");

        std::vector<VkDescriptorSetLayoutBinding> binds(bindings);
        for (uint32_t i = 0; i < bindings; ++i) {
            binds[i].binding = i;
            binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            binds[i].descriptorCount = 1;
            binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = bindings;
        dslci.pBindings = binds.data();
        VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
        check(vkCreateDescriptorSetLayout(device_, &dslci, nullptr, &set_layout), "vkCreateDescriptorSetLayout");
        set_layouts_.push_back(set_layout);

        VkPushConstantRange pcr{};
        pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pcr.offset = 0;
        pcr.size = push_bytes;

        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &set_layout;
        plci.pushConstantRangeCount = push_bytes ? 1u : 0u;
        plci.pPushConstantRanges = &pcr;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        check(vkCreatePipelineLayout(device_, &plci, nullptr, &layout), "vkCreatePipelineLayout");

        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.layout = layout;
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = mod;
        cpci.stage.pName = "main";

        // Pin 32 lanes: RADV defaults to wave64, which would make the Q8_1 subgroupMax span two
        // 32-element blocks and the row reduction cover the wrong lanes.
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rss{};
        rss.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
        rss.requiredSubgroupSize = 32;
        if (pin_subgroup_32) {
            cpci.stage.pNext = &rss;
        }

        Pipeline p;
        p.bindings = bindings;
        check(vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &cpci, nullptr, &p.pipe), "vkCreateComputePipelines");
        p.layout = layout;
        vkDestroyShaderModule(device_, mod, nullptr);

        ensure_desc_pool(64);
        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = desc_pool_;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &set_layout;
        check(vkAllocateDescriptorSets(device_, &dsai, &p.set), "vkAllocateDescriptorSets");
        p.ready = true;

        pipelines_.push_back({name, p});
        return p;
    }

    void write_buffers(Pipeline& p, const std::vector<std::pair<VkBuffer, VkDeviceSize>>& bufs) {
        std::vector<VkDescriptorBufferInfo> info(bufs.size());
        std::vector<VkWriteDescriptorSet> writes(bufs.size());
        for (size_t i = 0; i < bufs.size(); ++i) {
            info[i].buffer = bufs[i].first;
            info[i].offset = 0;
            info[i].range = bufs[i].second;
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = p.set;
            writes[i].dstBinding = (uint32_t) i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &info[i];
        }
        vkUpdateDescriptorSets(device_, (uint32_t) writes.size(), writes.data(), 0, nullptr);
    }

    void bind(VkCommandBuffer cmd, Pipeline& p) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &p.set, 0, nullptr);
    }

    void push(VkCommandBuffer cmd, Pipeline& p, const void* data, uint32_t bytes) {
        vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, bytes, data);
    }

    // Compute-to-compute dependency.  CUDA gets this for free from in-order stream semantics; Vulkan
    // does not, so every dispatch that consumes another dispatch's storage-buffer writes needs this
    // or it may read the buffer as it was before the producing dispatch ran.
    void dispatch_barrier(VkCommandBuffer cmd) {
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
                             &mb, 0, nullptr, 0, nullptr);
    }

    // ---- submission ----------------------------------------------------------------------------
    VkCommandBuffer begin_one_shot() {
        VkCommandBufferAllocateInfo cbai{};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = pool_;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        check(vkAllocateCommandBuffers(device_, &cbai, &cmd), "vkAllocateCommandBuffers");
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        check(vkBeginCommandBuffer(cmd, &bi), "vkBeginCommandBuffer");
        return cmd;
    }

    // Returns the wall time the GPU took, fences included - the honest number for a single dispatch
    // chain, and the one the bandwidth figures are computed from.
    double end_one_shot(VkCommandBuffer cmd) {
        check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer");
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        VkFence fence = VK_NULL_HANDLE;
        check(vkCreateFence(device_, &fci, nullptr, &fence), "vkCreateFence");

        const auto t0 = std::chrono::steady_clock::now();
        check(vkQueueSubmit(queue_, 1, &si, fence), "vkQueueSubmit");
        check(vkWaitForFences(device_, 1, &fence, VK_TRUE, UINT64_MAX), "vkWaitForFences");
        const auto t1 = std::chrono::steady_clock::now();

        vkDestroyFence(device_, fence, nullptr);
        vkFreeCommandBuffers(device_, pool_, 1, &cmd);
        return std::chrono::duration<double>(t1 - t0).count();
    }

    const Capabilities& caps() const { return caps_; }
    VkDevice device() const { return device_; }
    uint32_t queue_family() const { return queue_family_; }

private:
    void create_instance() {
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.pApplicationName = "strata-vulkan";
        app.apiVersion = VK_API_VERSION_1_2;

        std::vector<const char*> inst_ext;
        uint32_t ext_count = 0;
        vkEnumerateInstanceExtensionProperties(nullptr, &ext_count, nullptr);
        std::vector<VkExtensionProperties> exts(ext_count);
        vkEnumerateInstanceExtensionProperties(nullptr, &ext_count, exts.data());
        for (const auto& e : exts) {
            if (std::strcmp(e.extensionName, VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME) == 0) {
                inst_ext.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
            }
        }

        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;
        ici.enabledExtensionCount = (uint32_t) inst_ext.size();
        ici.ppEnabledExtensionNames = inst_ext.data();
        if (!inst_ext.empty()) {
            ici.flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
        }
        check(vkCreateInstance(&ici, nullptr, &instance_), "vkCreateInstance");
    }

    void pick_device(bool verbose) {
        uint32_t dev_count = 0;
        check(vkEnumeratePhysicalDevices(instance_, &dev_count, nullptr), "vkEnumeratePhysicalDevices");
        if (dev_count == 0) {
            throw std::runtime_error("no Vulkan physical devices");
        }
        std::vector<VkPhysicalDevice> devs(dev_count);
        check(vkEnumeratePhysicalDevices(instance_, &dev_count, devs.data()), "vkEnumeratePhysicalDevices");

        for (VkPhysicalDevice d : devs) {
            Capabilities c;
            if (!probe(d, c)) {
                continue;
            }
            if (verbose) {
                std::printf("  candidate: %s (vendor %04x, driver %u, api %u.%u.%u, subgroup %u/%u..%u)\n",
                            c.name.c_str(), c.vendor_id, c.driver_version, VK_VERSION_MAJOR(c.api_version),
                            VK_VERSION_MINOR(c.api_version), VK_VERSION_PATCH(c.api_version), c.subgroup_size,
                            c.min_subgroup_size, c.max_subgroup_size);
                std::printf("             integer_dot %s (4x8 signed accelerated %s), storage8 %s storage16 %s,"
                            " pin-32 %s\n",
                            c.integer_dot_product ? "yes" : "no", c.dot4x8_accelerated ? "yes" : "NO",
                            c.storage8 ? "yes" : "no", c.storage16 ? "yes" : "no",
                            c.required_subgroup_size_compute ? "yes" : "no");
            }
            // Must have: 8/16-bit storage, a 32-wide pinnable subgroup for compute, the dot product.
            if (!c.storage8 || !c.storage16 || !c.subgroup_size_control || !c.required_subgroup_size_compute ||
                !c.integer_dot_product) {
                if (verbose) {
                    std::printf("             -> skipped (missing a capability this port requires)\n");
                }
                continue;
            }
            const bool prefer = c.vendor_id == 0x1002 || physical_ == VK_NULL_HANDLE;   // AMD first
            if (prefer) {
                physical_ = d;
                caps_ = c;
            }
        }
        if (physical_ == VK_NULL_HANDLE) {
            throw std::runtime_error("no Vulkan device with the capabilities this port requires");
        }

        uint32_t qf_count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(physical_, &qf_count, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(qf_count);
        vkGetPhysicalDeviceQueueFamilyProperties(physical_, &qf_count, qfs.data());
        for (uint32_t i = 0; i < qf_count; ++i) {
            if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                queue_family_ = i;
                break;
            }
        }
    }

    void create_device() {
        VkPhysicalDeviceVulkan11Features f11{};
        f11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        f11.storageBuffer16BitAccess = VK_TRUE;
        f11.uniformAndStorageBuffer16BitAccess = VK_TRUE;

        VkPhysicalDeviceVulkan12Features f12{};
        f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        f12.pNext = &f11;
        f12.shaderInt8 = VK_TRUE;
        f12.shaderFloat16 = VK_TRUE;
        f12.storageBuffer8BitAccess = VK_TRUE;
        f12.uniformAndStorageBuffer8BitAccess = VK_TRUE;

        VkPhysicalDeviceShaderIntegerDotProductFeatures dot{};
        dot.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES;
        dot.pNext = &f12;
        dot.shaderIntegerDotProduct = VK_TRUE;

        VkPhysicalDeviceSubgroupSizeControlFeatures ssc{};
        ssc.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES;
        ssc.pNext = &dot;
        ssc.subgroupSizeControl = VK_TRUE;
        ssc.computeFullSubgroups = VK_TRUE;

        VkPhysicalDeviceFeatures base{};
        VkPhysicalDeviceFeatures2 feats2{};
        feats2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        feats2.pNext = &ssc;
        feats2.features = base;

        std::vector<const char*> dev_ext;
        uint32_t n = 0;
        vkEnumerateDeviceExtensionProperties(physical_, nullptr, &n, nullptr);
        std::vector<VkExtensionProperties> dexts(n);
        vkEnumerateDeviceExtensionProperties(physical_, nullptr, &n, dexts.data());
        auto has_ext = [&](const char* name) {
            for (const auto& e : dexts) {
                if (std::strcmp(e.extensionName, name) == 0) {
                    return true;
                }
            }
            return false;
        };
        if (has_ext(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME)) {
            dev_ext.push_back(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);
        }
        if (VK_VERSION_MINOR(caps_.api_version) < 3 && has_ext(VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME)) {
            dev_ext.push_back(VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME);
        }
        // Literal, not the macro: VK_KHR_portability_subset is declared in vulkan_beta.h behind
        // VK_ENABLE_BETA_EXTENSIONS, and this is the name the loader actually matches on.
        if (has_ext("VK_KHR_portability_subset")) {
            dev_ext.push_back("VK_KHR_portability_subset");
        }

        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = queue_family_;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;

        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.pNext = &feats2;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = (uint32_t) dev_ext.size();
        dci.ppEnabledExtensionNames = dev_ext.data();
        check(vkCreateDevice(physical_, &dci, nullptr, &device_), "vkCreateDevice");
        vkGetDeviceQueue(device_, queue_family_, 0, &queue_);

        VkCommandPoolCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpci.queueFamilyIndex = queue_family_;
        check(vkCreateCommandPool(device_, &cpci, nullptr, &pool_), "vkCreateCommandPool");
    }

    void ensure_desc_pool(uint32_t max_sets) {
        if (desc_pool_) {
            return;
        }
        VkDescriptorPoolSize size{};
        size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        size.descriptorCount = max_sets * 8;
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = max_sets;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = &size;
        check(vkCreateDescriptorPool(device_, &dpci, nullptr, &desc_pool_), "vkCreateDescriptorPool");
    }

    VkDeviceMemory mem_for(VkBuffer b) const {
        for (const auto& e : buffers_) {
            if (e.first == b) {
                return e.second;
            }
        }
        throw std::runtime_error("buffer was not allocated by this context");
    }

    uint32_t find_memory(uint32_t type_bits, VkMemoryPropertyFlags want) {
        VkPhysicalDeviceMemoryProperties mp{};
        vkGetPhysicalDeviceMemoryProperties(physical_, &mp);
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
            if ((type_bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) {
                return i;
            }
        }
        throw std::runtime_error("no memory type with the requested properties");
    }

    static std::vector<char> read_file(const std::string& path) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) {
            throw std::runtime_error("cannot open " + path);
        }
        const std::streamsize n = f.tellg();
        f.seekg(0);
        std::vector<char> buf((size_t) n);
        f.read(buf.data(), n);
        if (n == 0 || (size_t) n % 4 != 0) {
            throw std::runtime_error(path + " is empty or not a whole number of SPIR-V words");
        }
        return buf;
    }

    bool probe(VkPhysicalDevice d, Capabilities& c) {
        VkPhysicalDeviceProperties p{};
        vkGetPhysicalDeviceProperties(d, &p);
        c.name = p.deviceName;
        c.vendor_id = p.vendorID;
        c.driver_version = p.driverVersion;
        c.api_version = p.apiVersion;

        uint32_t n = 0;
        vkEnumerateDeviceExtensionProperties(d, nullptr, &n, nullptr);
        std::vector<VkExtensionProperties> exts(n);
        vkEnumerateDeviceExtensionProperties(d, nullptr, &n, exts.data());
        auto has = [&](const char* name) {
            for (const auto& e : exts) {
                if (std::strcmp(e.extensionName, name) == 0) {
                    return true;
                }
            }
            return false;
        };

        c.integer_dot_product = VK_VERSION_MINOR(p.apiVersion) >= 3 || has(VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME);

        VkPhysicalDeviceShaderIntegerDotProductProperties dp{};
        dp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES;
        VkPhysicalDeviceSubgroupSizeControlProperties ssp{};
        ssp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES;
        ssp.pNext = &dp;
        VkPhysicalDeviceVulkan11Properties v11{};
        v11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES;
        v11.pNext = &ssp;
        VkPhysicalDeviceProperties2 p2{};
        p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        p2.pNext = &v11;
        vkGetPhysicalDeviceProperties2(d, &p2);

        c.subgroup_size = v11.subgroupSize;
        c.min_subgroup_size = ssp.minSubgroupSize;
        c.max_subgroup_size = ssp.maxSubgroupSize;
        c.subgroup_size_control = has(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME) || VK_VERSION_MINOR(p.apiVersion) >= 3;
        c.required_subgroup_size_compute = (ssp.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0;
        c.dot4x8_accelerated = dp.integerDotProduct4x8BitPackedSignedAccelerated;
        c.dot4x8_unsigned_accelerated = dp.integerDotProduct4x8BitPackedUnsignedAccelerated;

        VkPhysicalDeviceVulkan12Features f12{};
        f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        VkPhysicalDeviceVulkan11Features f11{};
        f11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        f11.pNext = &f12;
        VkPhysicalDeviceFeatures2 q2{};
        q2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        q2.pNext = &f11;
        vkGetPhysicalDeviceFeatures2(d, &q2);
        c.storage8 = f12.storageBuffer8BitAccess;
        c.storage16 = f11.storageBuffer16BitAccess;
        return true;
    }

    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice physical_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    VkCommandPool pool_ = VK_NULL_HANDLE;
    VkDescriptorPool desc_pool_ = VK_NULL_HANDLE;
    uint32_t queue_family_ = 0;
    Capabilities caps_;
    std::vector<std::pair<std::string, Pipeline>> pipelines_;
    std::vector<VkDescriptorSetLayout> set_layouts_;
    std::vector<std::pair<VkBuffer, VkDeviceMemory>> buffers_;
};

}  // namespace svk
