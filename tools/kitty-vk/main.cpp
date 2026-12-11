#include <vulkan/vulkan.h>
#include "kitty_format.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

static void check(VkResult result, const char * what) {
    if (result != VK_SUCCESS) throw std::runtime_error(std::string(what) + ": " + std::to_string(result));
}

struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void * mapped = nullptr;
};

struct Runner {
    VkInstance instance = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
    VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
    VkCommandPool command_pool = VK_NULL_HANDLE;
    VkPipeline pack = VK_NULL_HANDLE, dequant = VK_NULL_HANDLE;
    VkDescriptorSet sets[2]{};
    Buffer buffers[3];
    uint64_t allocated = 0;

    Runner() {
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.apiVersion = VK_API_VERSION_1_0;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &app;
        check(vkCreateInstance(&ici, nullptr, &instance), "vkCreateInstance");
        uint32_t n = 0;
        check(vkEnumeratePhysicalDevices(instance, &n, nullptr), "enumerate devices");
        if (!n) throw std::runtime_error("no Vulkan device");
        std::vector<VkPhysicalDevice> devices(n);
        check(vkEnumeratePhysicalDevices(instance, &n, devices.data()), "enumerate devices");
        uint32_t family = UINT32_MAX;
        for (auto candidate : devices) {
            uint32_t count = 0;
            vkGetPhysicalDeviceQueueFamilyProperties(candidate, &count, nullptr);
            std::vector<VkQueueFamilyProperties> props(count);
            vkGetPhysicalDeviceQueueFamilyProperties(candidate, &count, props.data());
            for (uint32_t i = 0; i < count; ++i) if (props[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                physical = candidate; family = i; break;
            }
            if (physical) break;
        }
        if (!physical) throw std::runtime_error("no compute queue");
        VkPhysicalDeviceProperties prop{};
        vkGetPhysicalDeviceProperties(physical, &prop);
        std::cout << "device: " << prop.deviceName << "\n";
        float priority = 1.0f;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qci.queueFamilyIndex = family; qci.queueCount = 1; qci.pQueuePriorities = &priority;
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
        check(vkCreateDevice(physical, &dci, nullptr, &device), "vkCreateDevice");
        vkGetDeviceQueue(device, family, 0, &queue);
        make_buffer(buffers[0], 32768);
        make_buffer(buffers[1], 5248 * 9);
        make_buffer(buffers[2], 32768 * 8);
        std::cout << "allocated bytes: " << allocated << "\n";

        VkDescriptorSetLayoutBinding bindings[2]{};
        for (uint32_t i = 0; i < 2; ++i) {
            bindings[i].binding = i; bindings[i].descriptorCount = 1;
            bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo sl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        sl.bindingCount = 2; sl.pBindings = bindings;
        check(vkCreateDescriptorSetLayout(device, &sl, nullptr, &set_layout), "set layout");
        VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, 8};
        VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pl.setLayoutCount = 1; pl.pSetLayouts = &set_layout; pl.pushConstantRangeCount = 1; pl.pPushConstantRanges = &range;
        check(vkCreatePipelineLayout(device, &pl, nullptr, &pipeline_layout), "pipeline layout");
        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4};
        VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dp.maxSets = 2; dp.poolSizeCount = 1; dp.pPoolSizes = &ps;
        check(vkCreateDescriptorPool(device, &dp, nullptr, &descriptor_pool), "descriptor pool");
        VkDescriptorSetLayout layouts[2] = {set_layout, set_layout};
        VkDescriptorSetAllocateInfo ds{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ds.descriptorPool = descriptor_pool; ds.descriptorSetCount = 2; ds.pSetLayouts = layouts;
        check(vkAllocateDescriptorSets(device, &ds, sets), "descriptor sets");
        for (uint32_t s = 0; s < 2; ++s) for (uint32_t b = 0; b < 2; ++b) {
            uint32_t index = s == 0 ? b : b + 1;
            VkDescriptorBufferInfo bi{buffers[index].buffer, 0, VK_WHOLE_SIZE};
            VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            write.dstSet = sets[s]; write.dstBinding = b; write.descriptorCount = 1;
            write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; write.pBufferInfo = &bi;
            vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);
        }
        VkCommandPoolCreateInfo cp{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cp.queueFamilyIndex = family; cp.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        check(vkCreateCommandPool(device, &cp, nullptr, &command_pool), "command pool");
        pack = make_pipeline("kitty_pack.spv");
        dequant = make_pipeline("kitty_dequant.spv");
    }

    void make_buffer(Buffer & b, VkDeviceSize size) {
        VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        info.size = size; info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        check(vkCreateBuffer(device, &info, nullptr, &b.buffer), "vkCreateBuffer");
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device, b.buffer, &req);
        if (req.size > 64ull * 1024 * 1024 - allocated) throw std::runtime_error("device allocation cap exceeded");
        VkPhysicalDeviceMemoryProperties props{};
        vkGetPhysicalDeviceMemoryProperties(physical, &props);
        uint32_t type = UINT32_MAX;
        for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
            auto flags = props.memoryTypes[i].propertyFlags;
            if ((req.memoryTypeBits & (1u << i)) && (flags & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
                (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) { type = i; break; }
        }
        if (type == UINT32_MAX) throw std::runtime_error("no coherent host-visible memory");
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = req.size; ai.memoryTypeIndex = type;
        check(vkAllocateMemory(device, &ai, nullptr, &b.memory), "vkAllocateMemory");
        allocated += req.size;
        check(vkBindBufferMemory(device, b.buffer, b.memory, 0), "vkBindBufferMemory");
        check(vkMapMemory(device, b.memory, 0, size, 0, &b.mapped), "vkMapMemory");
    }

    VkPipeline make_pipeline(const char * path) {
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        if (!file) throw std::runtime_error(std::string("cannot open ") + path);
        auto size = file.tellg();
        if (size <= 0 || size % 4 != 0) throw std::runtime_error("invalid SPIR-V");
        std::vector<uint32_t> code(static_cast<size_t>(size) / 4);
        file.seekg(0); file.read(reinterpret_cast<char *>(code.data()), size);
        VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        sm.codeSize = static_cast<size_t>(size); sm.pCode = code.data();
        VkShaderModule module;
        check(vkCreateShaderModule(device, &sm, nullptr, &module), "shader module");
        VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; stage.module = module; stage.pName = "main";
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.stage = stage; ci.layout = pipeline_layout;
        VkPipeline pipeline;
        VkResult result = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &ci, nullptr, &pipeline);
        vkDestroyShaderModule(device, module, nullptr);
        check(result, "compute pipeline");
        return pipeline;
    }

    void dispatch(uint32_t boost) {
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = command_pool; ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ai.commandBufferCount = 1;
        VkCommandBuffer cmd;
        check(vkAllocateCommandBuffers(device, &ai, &cmd), "command buffer");
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        check(vkBeginCommandBuffer(cmd, &begin), "begin command buffer");
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pack);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout, 0, 1, &sets[0], 0, nullptr);
        vkCmdPushConstants(cmd, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &boost);
        vkCmdDispatch(cmd, 1, 1, 1);
        VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, dequant);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout, 0, 1, &sets[1], 0, nullptr);
        uint32_t page_base = 0;
        vkCmdPushConstants(cmd, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 4, 4, &page_base);
        vkCmdDispatch(cmd, 128, 1, 1);
        barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
        check(vkEndCommandBuffer(cmd), "end command buffer");
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount = 1; submit.pCommandBuffers = &cmd;
        check(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE), "queue submit");
        check(vkQueueWaitIdle(queue), "queue wait");
        vkFreeCommandBuffers(device, command_pool, 1, &cmd);
    }

    void expand(uint32_t base, uint32_t count) {
        if (count == 0 || count > 8 || base + count > 8) throw std::runtime_error("invalid page range");
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = command_pool; ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ai.commandBufferCount = 1;
        VkCommandBuffer cmd;
        check(vkAllocateCommandBuffers(device, &ai, &cmd), "command buffer");
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        check(vkBeginCommandBuffer(cmd, &begin), "begin command buffer");
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, dequant);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout, 0, 1, &sets[1], 0, nullptr);
        uint32_t params[2] = {16, base};
        vkCmdPushConstants(cmd, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(params), params);
        vkCmdDispatch(cmd, 128, count, 1);
        VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT; barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
        check(vkEndCommandBuffer(cmd), "end command buffer");
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount = 1; submit.pCommandBuffers = &cmd;
        check(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE), "queue submit");
        check(vkQueueWaitIdle(queue), "queue wait");
        vkFreeCommandBuffers(device, command_pool, 1, &cmd);
    }

    ~Runner() {
        if (device) {
            vkDeviceWaitIdle(device);
            if (pack) vkDestroyPipeline(device, pack, nullptr);
            if (dequant) vkDestroyPipeline(device, dequant, nullptr);
            if (command_pool) vkDestroyCommandPool(device, command_pool, nullptr);
            if (descriptor_pool) vkDestroyDescriptorPool(device, descriptor_pool, nullptr);
            if (pipeline_layout) vkDestroyPipelineLayout(device, pipeline_layout, nullptr);
            if (set_layout) vkDestroyDescriptorSetLayout(device, set_layout, nullptr);
            for (auto & b : buffers) {
                if (b.mapped) vkUnmapMemory(device, b.memory);
                if (b.buffer) vkDestroyBuffer(device, b.buffer, nullptr);
                if (b.memory) vkFreeMemory(device, b.memory, nullptr);
            }
            vkDestroyDevice(device, nullptr);
        }
        if (instance) vkDestroyInstance(instance, nullptr);
    }
};

static bool run_case(Runner & r, const char * name, uint32_t boost, bool mixed) {
    auto * input = static_cast<uint16_t *>(r.buffers[0].mapped);
    std::fill(input, input + 128 * 128, uint16_t(0));
    std::vector<uint32_t> expected(1312, 0);
    for (uint32_t c = 0; c < 128; ++c) {
        uint32_t slot = c < boost ? c : boost;
        expected[128 + c / 4] |= slot << (8 * (c % 4));
    }
    if (mixed) {
        for (uint32_t t = 0; t < 128; ++t) {
            input[t] = (t & 1) ? 0x4b80 : 0; // 15
            for (uint32_t c = 1; c < 16; ++c) input[c * 128 + t] = 0x4400; // 4
            input[16 * 128 + t] = (t & 1) ? 0x4200 : 0; // 3
        }
        expected[0] = 0x00003c00;
        expected[8] = 0x00003c00;
        expected[64] = 0x00008000;
        expected[72] = 0x00008000;
        for (uint32_t c = 1; c < 16; ++c) expected[64 + c / 2] |= 0x4400u << (16 * (c % 2));
        for (uint32_t w = 0; w < 8; ++w) {
            expected[160 + w] = 0xcccccccc;
            expected[160 + 16 * 8 + w] = 0xcccccccc;
            expected[1184 + w] = 0xcccccccc;
        }
    }
    std::memset(r.buffers[1].mapped, 0, 5248);
    std::memset(r.buffers[2].mapped, 0xa5, 32768);
    r.dispatch(boost);
    auto * actual = static_cast<uint32_t *>(r.buffers[1].mapped);
    for (size_t i = 0; i < expected.size(); ++i) if (actual[i] != expected[i]) {
        std::cerr << name << " FAIL page word " << i << " expected 0x" << std::hex << expected[i] << " got 0x" << actual[i] << std::dec << "\n";
        return false;
    }
    auto * output = static_cast<uint16_t *>(r.buffers[2].mapped);
    for (size_t c = 0; c < 128; ++c) for (size_t t = 0; t < 128; ++t)
        if (input[c * 128 + t] != output[t * 128 + c]) {
            std::cerr << name << " FAIL output " << t * 128 + c << " expected 0x" << std::hex << input[c * 128 + t] << " got 0x" << output[t * 128 + c] << std::dec << "\n";
            return false;
        }
    std::cout << name << " PASS\n";
    return true;
}

static bool run_rounding_case(Runner & r) {
    auto * input = static_cast<uint16_t *>(r.buffers[0].mapped);
    std::fill(input, input + 128 * 128, uint16_t(0));
    for (uint32_t t = 0; t < 128; t += 4) {
        input[t + 1] = 0x4200; // 3
        input[t + 2] = 0x3800; // 0.5
    }
    std::vector<uint32_t> expected(1312, 0);
    expected[0] = 0x00003266; // 3/15 rounded to FP16
    expected[64] = 0x00008000; // negative zero
    for (uint32_t c = 0; c < 128; ++c) {
        uint32_t slot = c < 16 ? c : 16;
        expected[128 + c / 4] |= slot << (8 * (c % 4));
    }
    for (uint32_t w = 0; w < 8; ++w) {
        expected[160 + w] = 0x3c3c3c3c; // codes 0,15,3,0
        expected[1184 + w] = 0x0c0c0c0c;
    }
    std::memset(r.buffers[1].mapped, 0, 5248);
    r.dispatch(16);
    auto * actual = static_cast<uint32_t *>(r.buffers[1].mapped);
    for (size_t i = 0; i < expected.size(); ++i) if (actual[i] != expected[i]) {
        std::cerr << "FP16 boundary FAIL page word " << i << " expected 0x" << std::hex << expected[i] << " got 0x" << actual[i] << std::dec << "\n";
        return false;
    }
    auto * output = static_cast<uint16_t *>(r.buffers[2].mapped);
    for (uint32_t c = 0; c < 128; ++c) for (uint32_t t = 0; t < 128; ++t) {
        const uint16_t value = c != 0 ? 0 : ((t % 4 == 1) ? 0x4200 : (t % 4 == 2 ? 0x38cc : 0));
        if (output[t * 128 + c] != value) {
            std::cerr << "FP16 boundary FAIL output " << t * 128 + c << " expected 0x" << std::hex << value << " got 0x" << output[t * 128 + c] << std::dec << "\n";
            return false;
        }
    }
    std::cout << "FP16 boundary PASS\n";
    return true;
}

static bool cpu_cross_check(Runner & r, const char * name, int variant) {
    auto * gpu_input = static_cast<uint16_t *>(r.buffers[0].mapped);
    std::vector<float> input(128 * 128);
    uint32_t state = 0x12345678u;
    for (uint32_t t = 0; t < 128; ++t) for (uint32_t c = 0; c < 128; ++c) {
        state = state * 1664525u + 1013904223u;
        float value = float(int((state >> 16) & 2047u) - 1024) / 256.0f;
        if (variant == 1 && c == 7) value = 2.0f;
        if (variant == 2 && c == 37 && t == 63) value = 1024.0f;
        if (variant == 3 && c < 16) value *= 2.0f;
        uint16_t bits = kitty::f32_to_f16_bits(value);
        gpu_input[c * 128 + t] = bits;
        input[t * 128 + c] = kitty::f16_bits_to_f32(bits);
    }
    kitty::KittyKPage cpu{};
    kitty::Status status = kitty::encode_k_page(input.data(), &cpu);
    if (status != kitty::OK) {
        std::cerr << name << " CPU encode FAIL status " << int(status) << "\n";
        return false;
    }
    std::memset(r.buffers[1].mapped, 0, 5248);
    r.dispatch(16);
    kitty::KittyKPage gpu{};
    std::memcpy(&gpu, r.buffers[1].mapped, sizeof(gpu));
    auto * a = reinterpret_cast<const uint8_t *>(&cpu);
    auto * b = reinterpret_cast<const uint8_t *>(&gpu);
    size_t diff = 0;
    while (diff < sizeof(cpu) && a[diff] == b[diff]) ++diff;
    bool ok = diff == sizeof(cpu);
    if (!ok) {
        std::cerr << name << " page FAIL first differing offset " << diff << " cpu=0x" << std::hex
                  << unsigned(a[diff]) << " gpu=0x" << unsigned(b[diff]) << std::dec << "\n";
    } else {
        std::cout << name << " page PASS 5248 bytes\n";
    }
    std::vector<float> cpu_values(128 * 128), gpu_values(128 * 128);
    auto cs = kitty::decode_k_page(cpu, cpu_values.data());
    auto gs = kitty::decode_k_page(gpu, gpu_values.data());
    if (cs != kitty::OK || gs != kitty::OK) {
        std::cerr << name << " CPU decode FAIL statuses " << int(cs) << "," << int(gs) << "\n";
        return false;
    }
    auto mismatch = std::mismatch(cpu_values.begin(), cpu_values.end(), gpu_values.begin());
    if (mismatch.first != cpu_values.end()) {
        std::cerr << name << " CPU decode FAIL first differing element " << (mismatch.first - cpu_values.begin()) << "\n";
        ok = false;
    } else {
        std::cout << name << " CPU decode PASS 16384 values\n";
    }
    return ok;
}

static bool expansion_case(Runner & r, const char * name, int variant) {
    std::vector<uint16_t> expected(8 * 128 * 128);
    auto * pages = static_cast<uint8_t *>(r.buffers[1].mapped);
    std::memset(pages, 0, 5248 * 9);
    for (uint32_t p = 0; p < 8; ++p) {
        std::vector<float> input(128 * 128), decoded(128 * 128);
        uint32_t state = 0x12345678u + p * 0x10203u;
        for (uint32_t t = 0; t < 128; ++t) for (uint32_t c = 0; c < 128; ++c) {
            state = state * 1664525u + 1013904223u;
            float v = float(int((state >> 16) & 2047u) - 1024) / 256.0f;
            if (variant == 1 && c == 7) v = float(p + 1);
            if (variant == 2 && c == 37 && t == 63) v = 1024.0f;
            if (variant == 3 && c < 16) v *= 2.0f;
            input[t * 128 + c] = kitty::f16_bits_to_f32(kitty::f32_to_f16_bits(v));
        }
        kitty::KittyKPage page{};
        if (kitty::encode_k_page(input.data(), &page) != kitty::OK ||
            kitty::decode_k_page(page, decoded.data()) != kitty::OK) throw std::runtime_error("CPU page error");
        std::memcpy(pages + p * 5248, &page, sizeof(page));
        for (size_t i = 0; i < decoded.size(); ++i) expected[p * 16384 + i] = kitty::f32_to_f16_bits(decoded[i]);
    }
    r.expand(0, 8);
    auto * output = static_cast<uint16_t *>(r.buffers[2].mapped);
    std::vector<uint16_t> combined(output, output + expected.size());
    auto mismatch = std::mismatch(expected.begin(), expected.end(), combined.begin());
    bool ok = mismatch.first == expected.end();
    if (ok) std::cout << name << " CPU bytes PASS " << expected.size() * 2 << " bytes\n";
    else std::cerr << name << " CPU bytes FAIL first byte " << 2 * (mismatch.first - expected.begin()) << "\n";
    r.expand(3, 4);
    auto nonzero = std::mismatch(expected.begin() + 3 * 16384, expected.begin() + 7 * 16384, output);
    if (nonzero.first == expected.begin() + 7 * 16384) {
        std::cout << name << " base=3 CPU bytes PASS 131072 bytes\n";
    } else {
        std::cerr << name << " base=3 CPU bytes FAIL first byte "
                  << 2 * (nonzero.first - (expected.begin() + 3 * 16384)) << "\n";
        ok = false;
    }
    std::vector<uint16_t> single(expected.size());
    for (uint32_t p = 0; p < 8; ++p) {
        r.expand(p, 1);
        std::copy(output, output + 16384, single.begin() + p * 16384);
    }
    auto multi = std::mismatch(combined.begin(), combined.end(), single.begin());
    if (multi.first == combined.end()) std::cout << name << " 8 pages vs singles PASS " << expected.size() * 2 << " bytes\n";
    else {
        std::cerr << name << " 8 pages vs singles FAIL first byte " << 2 * (multi.first - combined.begin()) << "\n";
        ok = false;
    }
    return ok;
}

int main() {
    try {
        Runner r;
        bool ok = run_case(r, "constant boost=0", 0, false);
        ok = run_case(r, "constant boost=16", 16, false) && ok;
        ok = run_case(r, "promoted and unpromoted", 16, true) && ok;
        ok = run_rounding_case(r) && ok;
        ok = cpu_cross_check(r, "random boost=16", 0) && ok;
        ok = cpu_cross_check(r, "constant channel boost=16", 1) && ok;
        ok = cpu_cross_check(r, "extreme outlier boost=16", 2) && ok;
        ok = cpu_cross_check(r, "boosted channels boost=16", 3) && ok;
        ok = expansion_case(r, "expand random", 0) && ok;
        ok = expansion_case(r, "expand constant channel", 1) && ok;
        ok = expansion_case(r, "expand extreme outlier", 2) && ok;
        ok = expansion_case(r, "expand mixed", 3) && ok;
        return ok ? 0 : 1;
    } catch (const std::exception & e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 2;
    }
}
