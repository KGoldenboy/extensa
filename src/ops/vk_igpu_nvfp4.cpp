#include "extensa/ops/vk_igpu_nvfp4.hpp"
#include "extensa/core/win_compat.hpp"
#include "vk_igpu_nvfp4_spv.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace extensa::ops {
namespace {

using VkFlags = uint32_t;
using VkBool32 = uint32_t;
using VkDeviceSize = uint64_t;
using VkResult = int32_t;
using VkInstance = void*;
using VkPhysicalDevice = void*;
using VkDevice = void*;
using VkQueue = void*;
using VkCommandPool = uint64_t;
using VkCommandBuffer = void*;
using VkBuffer = uint64_t;
using VkDeviceMemory = uint64_t;
using VkDescriptorSetLayout = uint64_t;
using VkPipelineLayout = uint64_t;
using VkShaderModule = uint64_t;
using VkPipeline = uint64_t;
using VkDescriptorPool = uint64_t;
using VkDescriptorSet = uint64_t;
using VkFence = uint64_t;

struct VkApplicationInfo {
    uint32_t sType;
    const void* pNext;
    const char* pApplicationName;
    uint32_t applicationVersion;
    const char* pEngineName;
    uint32_t engineVersion;
    uint32_t apiVersion;
};
struct VkInstanceCreateInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    const VkApplicationInfo* pApplicationInfo;
    uint32_t enabledLayerCount;
    const char* const* ppEnabledLayerNames;
    uint32_t enabledExtensionCount;
    const char* const* ppEnabledExtensionNames;
};
struct VkDeviceQueueCreateInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    uint32_t queueFamilyIndex;
    uint32_t queueCount;
    const float* pQueuePriorities;
};
struct VkPhysicalDeviceFeatures {
    VkBool32 f[55];
};
struct VkPhysicalDeviceVulkan12Features {
    uint32_t sType;
    void* pNext;
    VkBool32 samplerMirrorClampToEdge;
    VkBool32 drawIndirectCount;
    VkBool32 storageBuffer8BitAccess;
    VkBool32 uniformAndStorageBuffer8BitAccess;
    VkBool32 storagePushConstant8;
    VkBool32 shaderBufferInt64Atomics;
    VkBool32 shaderSharedInt64Atomics;
    VkBool32 shaderFloat16;
    VkBool32 shaderInt8;
    VkBool32 descriptorIndexing;
    VkBool32 pad_di[23];
    VkBool32 bufferDeviceAddress;
    VkBool32 bufferDeviceAddressCaptureReplay;
    VkBool32 bufferDeviceAddressMultiDevice;
    VkBool32 pad_tail[12];
};
struct VkDeviceCreateInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    uint32_t queueCreateInfoCount;
    const VkDeviceQueueCreateInfo* pQueueCreateInfos;
    uint32_t enabledLayerCount;
    const char* const* ppEnabledLayerNames;
    uint32_t enabledExtensionCount;
    const char* const* ppEnabledExtensionNames;
    const VkPhysicalDeviceFeatures* pEnabledFeatures;
};
struct VkExtensionProperties {
    char extensionName[256];
    uint32_t specVersion;
};
struct VkPhysicalDeviceProperties2 {
    uint32_t sType;
    void* pNext;
    uint8_t props[824];
};
struct VkPhysicalDeviceExternalMemoryHostPropertiesEXT {
    uint32_t sType;
    void* pNext;
    VkDeviceSize minImportedHostPointerAlignment;
};
struct VkPhysicalDeviceMaintenance3Properties {
    uint32_t sType;
    void* pNext;
    uint32_t maxPerSetDescriptors;
    VkDeviceSize maxMemoryAllocationSize;
};
struct VkExternalMemoryBufferCreateInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags handleTypes;
};
struct VkBufferCreateInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    VkDeviceSize size;
    VkFlags usage;
    uint32_t sharingMode;
    uint32_t queueFamilyIndexCount;
    const uint32_t* pQueueFamilyIndices;
};
struct VkMemoryRequirements {
    VkDeviceSize size;
    VkDeviceSize alignment;
    uint32_t memoryTypeBits;
};
struct VkMemoryAllocateFlagsInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    uint32_t deviceMask;
};
struct VkImportMemoryHostPointerInfoEXT {
    uint32_t sType;
    const void* pNext;
    VkFlags handleType;
    void* pHostPointer;
};
struct VkMemoryAllocateInfo {
    uint32_t sType;
    const void* pNext;
    VkDeviceSize allocationSize;
    uint32_t memoryTypeIndex;
};
struct VkMemoryHostPointerPropertiesEXT {
    uint32_t sType;
    void* pNext;
    uint32_t memoryTypeBits;
};
struct VkBufferDeviceAddressInfo {
    uint32_t sType;
    const void* pNext;
    VkBuffer buffer;
};
struct VkDescriptorSetLayoutBinding {
    uint32_t binding;
    uint32_t descriptorType;
    uint32_t descriptorCount;
    VkFlags stageFlags;
    const void* pImmutableSamplers;
};
struct VkDescriptorSetLayoutCreateInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    uint32_t bindingCount;
    const VkDescriptorSetLayoutBinding* pBindings;
};
struct VkPipelineLayoutCreateInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    uint32_t setLayoutCount;
    const VkDescriptorSetLayout* pSetLayouts;
    uint32_t pushConstantRangeCount;
    const void* pPushConstantRanges;
};
struct VkShaderModuleCreateInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    size_t codeSize;
    const uint32_t* pCode;
};
struct VkPipelineShaderStageCreateInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    VkFlags stage;
    VkShaderModule module;
    const char* pName;
    const void* pSpecializationInfo;
};
struct VkComputePipelineCreateInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    VkPipelineShaderStageCreateInfo stage;
    VkPipelineLayout layout;
    VkPipeline basePipelineHandle;
    int32_t basePipelineIndex;
};
struct VkDescriptorPoolSize {
    uint32_t type;
    uint32_t descriptorCount;
};
struct VkDescriptorPoolCreateInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    uint32_t maxSets;
    uint32_t poolSizeCount;
    const VkDescriptorPoolSize* pPoolSizes;
};
struct VkDescriptorSetAllocateInfo {
    uint32_t sType;
    const void* pNext;
    VkDescriptorPool descriptorPool;
    uint32_t descriptorSetCount;
    const VkDescriptorSetLayout* pSetLayouts;
};
struct VkDescriptorBufferInfo {
    VkBuffer buffer;
    VkDeviceSize offset;
    VkDeviceSize range;
};
struct VkWriteDescriptorSet {
    uint32_t sType;
    const void* pNext;
    VkDescriptorSet dstSet;
    uint32_t dstBinding;
    uint32_t dstArrayElement;
    uint32_t descriptorCount;
    uint32_t descriptorType;
    const void* pImageInfo;
    const VkDescriptorBufferInfo* pBufferInfo;
    const void* pTexelBufferView;
};
struct VkCommandPoolCreateInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    uint32_t queueFamilyIndex;
};
struct VkCommandBufferAllocateInfo {
    uint32_t sType;
    const void* pNext;
    VkCommandPool commandPool;
    uint32_t level;
    uint32_t commandBufferCount;
};
struct VkCommandBufferBeginInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    const void* pInheritanceInfo;
};
struct VkMemoryBarrier {
    uint32_t sType;
    const void* pNext;
    VkFlags srcAccessMask;
    VkFlags dstAccessMask;
};
struct VkSubmitInfo {
    uint32_t sType;
    const void* pNext;
    uint32_t waitSemaphoreCount;
    const void* pWaitSemaphores;
    const VkFlags* pWaitDstStageMask;
    uint32_t commandBufferCount;
    const VkCommandBuffer* pCommandBuffers;
    uint32_t signalSemaphoreCount;
    const void* pSignalSemaphores;
};
struct VkFenceCreateInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
};
struct VkMemoryType {
    VkFlags propertyFlags;
    uint32_t heapIndex;
};
struct VkMemoryHeap {
    VkDeviceSize size;
    VkFlags flags;
};
struct VkPhysicalDeviceMemoryProperties {
    uint32_t memoryTypeCount;
    VkMemoryType memoryTypes[32];
    uint32_t memoryHeapCount;
    VkMemoryHeap memoryHeaps[16];
};
struct VkQueueFamilyProperties {
    VkFlags queueFlags;
    uint32_t queueCount;
    uint32_t timestampValidBits;
    uint32_t minImgGran[3];
};

struct alignas(16) MetaPod {
    uint64_t expert_addrs[VkIgpuNvfp4::kMaxUnique];
    uint32_t uoff[VkIgpuNvfp4::kMaxUnique];
    uint32_t ucnt[VkIgpuNvfp4::kMaxUnique];
    uint32_t ptok[VkIgpuNvfp4::kMaxPairs];
    float pw[VkIgpuNvfp4::kMaxPairs];
    uint32_t num_unique;
    uint32_t batch;
    uint32_t pad0;
    uint32_t pad1;
};

struct GpuBuf {
    VkBuffer buf{0};
    VkDeviceMemory mem{0};
    void* mapped{nullptr};
    size_t bytes{0};
};

}  // namespace

struct VkIgpuNvfp4::Impl {
    void* lib{nullptr};
    VkInstance inst{nullptr};
    VkDevice dev{nullptr};
    VkQueue queue{nullptr};

    const uint8_t* host_base{nullptr};
    uint64_t host_bytes{0};
    VkBuffer arena_buf{0};
    VkDeviceMemory arena_mem{0};
    uint64_t arena_bda{0};

    GpuBuf buf_x{};
    GpuBuf buf_inter{};
    GpuBuf buf_y{};
    GpuBuf buf_meta{};

    VkDescriptorSetLayout dsl{0};
    VkPipelineLayout pl{0};
    VkShaderModule sm_gu{0};
    VkShaderModule sm_da{0};
    VkPipeline pipe_gu{0};
    VkPipeline pipe_da{0};
    VkDescriptorPool dpool{0};
    VkDescriptorSet dsets[2]{0, 0};
    VkCommandPool cpool{0};
    VkCommandBuffer cmds[kMaxUnique]{};  // pre-recorded for num_unique = 1..64!
    VkFence fence{0};

    // Function pointers
    void (*vkDestroyInstance)(VkInstance, const void*){nullptr};
    void (*vkDestroyDevice)(VkDevice, const void*){nullptr};
    VkResult (*vkDeviceWaitIdle)(VkDevice){nullptr};
    void (*vkDestroyBuffer)(VkDevice, VkBuffer, const void*){nullptr};
    void (*vkFreeMemory)(VkDevice, VkDeviceMemory, const void*){nullptr};
    void (*vkUnmapMemory)(VkDevice, VkDeviceMemory){nullptr};
    void (*vkDestroyDescriptorSetLayout)(VkDevice, VkDescriptorSetLayout, const void*){nullptr};
    void (*vkDestroyPipelineLayout)(VkDevice, VkPipelineLayout, const void*){nullptr};
    void (*vkDestroyShaderModule)(VkDevice, VkShaderModule, const void*){nullptr};
    void (*vkDestroyPipeline)(VkDevice, VkPipeline, const void*){nullptr};
    void (*vkDestroyDescriptorPool)(VkDevice, VkDescriptorPool, const void*){nullptr};
    void (*vkDestroyCommandPool)(VkDevice, VkCommandPool, const void*){nullptr};
    void (*vkDestroyFence)(VkDevice, VkFence, const void*){nullptr};
    VkResult (*vkQueueSubmit)(VkQueue, uint32_t, const VkSubmitInfo*, VkFence){nullptr};
    VkResult (*vkWaitForFences)(VkDevice, uint32_t, const VkFence*, VkBool32, uint64_t){nullptr};
    VkResult (*vkResetFences)(VkDevice, uint32_t, const VkFence*){nullptr};
};

bool VkIgpuNvfp4::init(void* host_arena_base, uint64_t host_arena_bytes, std::string& info) {
    release();
    info.clear();
    if (!host_arena_base || host_arena_bytes == 0) {
        info = "no host expert arena";
        return false;
    }

    void* lib = extensa::compat::dl_open(extensa::compat::kVulkanLibName);
    if (!lib) {
        info = std::string(extensa::compat::kVulkanLibName) + " not available";
        return false;
    }

    auto vkCreateInstance = reinterpret_cast<VkResult (*)(const VkInstanceCreateInfo*, const void*, VkInstance*)>(
        extensa::compat::dl_sym(lib, "vkCreateInstance"));
    auto vkDestroyInstance =
        reinterpret_cast<void (*)(VkInstance, const void*)>(extensa::compat::dl_sym(lib, "vkDestroyInstance"));
    auto vkEnumeratePhysicalDevices = reinterpret_cast<VkResult (*)(VkInstance, uint32_t*, VkPhysicalDevice*)>(
        extensa::compat::dl_sym(lib, "vkEnumeratePhysicalDevices"));
    auto vkGetPhysicalDeviceProperties = reinterpret_cast<void (*)(VkPhysicalDevice, void*)>(
        extensa::compat::dl_sym(lib, "vkGetPhysicalDeviceProperties"));
    auto vkGetPhysicalDeviceProperties2 = reinterpret_cast<void (*)(VkPhysicalDevice, VkPhysicalDeviceProperties2*)>(
        extensa::compat::dl_sym(lib, "vkGetPhysicalDeviceProperties2"));
    auto vkGetPhysicalDeviceMemoryProperties =
        reinterpret_cast<void (*)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties*)>(
            extensa::compat::dl_sym(lib, "vkGetPhysicalDeviceMemoryProperties"));
    auto vkGetPhysicalDeviceQueueFamilyProperties =
        reinterpret_cast<void (*)(VkPhysicalDevice, uint32_t*, VkQueueFamilyProperties*)>(
            extensa::compat::dl_sym(lib, "vkGetPhysicalDeviceQueueFamilyProperties"));
    auto vkEnumerateDeviceExtensionProperties =
        reinterpret_cast<VkResult (*)(VkPhysicalDevice, const char*, uint32_t*, VkExtensionProperties*)>(
            extensa::compat::dl_sym(lib, "vkEnumerateDeviceExtensionProperties"));
    auto vkCreateDevice =
        reinterpret_cast<VkResult (*)(VkPhysicalDevice, const VkDeviceCreateInfo*, const void*, VkDevice*)>(
            extensa::compat::dl_sym(lib, "vkCreateDevice"));
    auto vkGetDeviceProcAddr =
        reinterpret_cast<void* (*)(VkDevice, const char*)>(extensa::compat::dl_sym(lib, "vkGetDeviceProcAddr"));

    if (!vkCreateInstance || !vkDestroyInstance || !vkEnumeratePhysicalDevices || !vkGetPhysicalDeviceProperties ||
        !vkGetPhysicalDeviceProperties2 || !vkGetPhysicalDeviceMemoryProperties ||
        !vkGetPhysicalDeviceQueueFamilyProperties || !vkEnumerateDeviceExtensionProperties ||
        !vkCreateDevice || !vkGetDeviceProcAddr) {
        extensa::compat::dl_close(lib);
        info = "Vulkan 1.2+ symbols missing";
        return false;
    }

    VkApplicationInfo app{0, nullptr, "extensa", 1, "extensa", 1, (1u << 22) | (3u << 12)};
    VkInstanceCreateInfo ici{1, nullptr, 0, &app, 0, nullptr, 0, nullptr};
    VkInstance inst = nullptr;
    if (vkCreateInstance(&ici, nullptr, &inst) != 0 || !inst) {
        extensa::compat::dl_close(lib);
        info = "vkCreateInstance failed";
        return false;
    }

    uint32_t ndev = 0;
    vkEnumeratePhysicalDevices(inst, &ndev, nullptr);
    std::vector<VkPhysicalDevice> pdevs(ndev);
    if (ndev > 0) vkEnumeratePhysicalDevices(inst, &ndev, pdevs.data());

    VkPhysicalDevice igpu = nullptr;
    uint32_t comp_qf = 0;
    uint64_t min_host_align = 4096;
    uint64_t max_alloc_bytes = 0;
    std::string dev_name;

    for (VkPhysicalDevice pd : pdevs) {
        uint8_t props[1024]{};
        vkGetPhysicalDeviceProperties(pd, props);
        const uint32_t api_ver = *reinterpret_cast<uint32_t*>(props + 0);
        const uint32_t dtype = *reinterpret_cast<uint32_t*>(props + 16);
        if (dtype != 1u) continue;  // VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU only!
        if (api_ver < ((1u << 22) | (2u << 12))) continue;

        uint32_t n_ext = 0;
        vkEnumerateDeviceExtensionProperties(pd, nullptr, &n_ext, nullptr);
        std::vector<VkExtensionProperties> exts(n_ext);
        if (n_ext > 0) vkEnumerateDeviceExtensionProperties(pd, nullptr, &n_ext, exts.data());
        bool has_ext_host = false;
        for (const auto& e : exts) {
            if (std::strcmp(e.extensionName, "VK_EXT_external_memory_host") == 0) {
                has_ext_host = true;
                break;
            }
        }
        if (!has_ext_host) continue;

        uint32_t n_qf = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &n_qf, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(n_qf);
        if (n_qf > 0) vkGetPhysicalDeviceQueueFamilyProperties(pd, &n_qf, qfs.data());
        int32_t found_qf = -1;
        for (uint32_t q = 0; q < n_qf; ++q) {
            if (qfs[q].queueFlags & 0x2u) {  // VK_QUEUE_COMPUTE_BIT
                found_qf = static_cast<int32_t>(q);
                break;
            }
        }
        if (found_qf < 0) continue;

        VkPhysicalDeviceExternalMemoryHostPropertiesEXT emh{1000178002, nullptr, 4096};
        VkPhysicalDeviceMaintenance3Properties m3{1000168000, &emh, 0, 0};
        VkPhysicalDeviceProperties2 p2{1000059001, &m3, {}};
        vkGetPhysicalDeviceProperties2(pd, &p2);

        igpu = pd;
        comp_qf = static_cast<uint32_t>(found_qf);
        min_host_align = std::max<uint64_t>(4096, emh.minImportedHostPointerAlignment);
        max_alloc_bytes = m3.maxMemoryAllocationSize;
        dev_name = reinterpret_cast<const char*>(props + 20);
        break;
    }

    if (!igpu) {
        vkDestroyInstance(inst, nullptr);
        extensa::compat::dl_close(lib);
        info = "no integrated Vulkan GPU with VK_EXT_external_memory_host";
        return false;
    }

    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(host_arena_base);
    if ((base_addr % min_host_align) != 0 || (host_arena_bytes % min_host_align) != 0) {
        vkDestroyInstance(inst, nullptr);
        extensa::compat::dl_close(lib);
        info = "host arena alignment mismatch for iGPU import";
        return false;
    }
    if (max_alloc_bytes > 0 && host_arena_bytes > max_alloc_bytes) {
        vkDestroyInstance(inst, nullptr);
        extensa::compat::dl_close(lib);
        info = "host arena exceeds iGPU maxMemoryAllocationSize";
        return false;
    }

    VkPhysicalDeviceMemoryProperties mem_props{};
    vkGetPhysicalDeviceMemoryProperties(igpu, &mem_props);

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{2, nullptr, 0, comp_qf, 1, &prio};
    VkPhysicalDeviceFeatures feats{};
    feats.f[48] = 1;  // shaderInt64
    VkPhysicalDeviceVulkan12Features v12{};
    v12.sType = 51;  // VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES
    v12.shaderFloat16 = 1;
    v12.bufferDeviceAddress = 1;
    const char* dev_exts[] = {"VK_EXT_external_memory_host"};
    VkDeviceCreateInfo dci{3, &v12, 0, 1, &qci, 0, nullptr, 1, dev_exts, &feats};
    VkDevice dev = nullptr;
    if (vkCreateDevice(igpu, &dci, nullptr, &dev) != 0 || !dev) {
        vkDestroyInstance(inst, nullptr);
        extensa::compat::dl_close(lib);
        info = "vkCreateDevice failed on " + dev_name;
        return false;
    }

    impl_ = new Impl();
    impl_->lib = lib;
    impl_->inst = inst;
    impl_->dev = dev;
    impl_->host_base = static_cast<const uint8_t*>(host_arena_base);
    impl_->host_bytes = host_arena_bytes;
    impl_->vkDestroyInstance = vkDestroyInstance;

    auto fn = [&](const char* name) { return vkGetDeviceProcAddr(dev, name); };
    impl_->vkDestroyDevice = reinterpret_cast<void (*)(VkDevice, const void*)>(fn("vkDestroyDevice"));
    impl_->vkDeviceWaitIdle = reinterpret_cast<VkResult (*)(VkDevice)>(fn("vkDeviceWaitIdle"));
    impl_->vkDestroyBuffer = reinterpret_cast<void (*)(VkDevice, VkBuffer, const void*)>(fn("vkDestroyBuffer"));
    impl_->vkFreeMemory = reinterpret_cast<void (*)(VkDevice, VkDeviceMemory, const void*)>(fn("vkFreeMemory"));
    impl_->vkUnmapMemory = reinterpret_cast<void (*)(VkDevice, VkDeviceMemory)>(fn("vkUnmapMemory"));
    impl_->vkDestroyDescriptorSetLayout =
        reinterpret_cast<void (*)(VkDevice, VkDescriptorSetLayout, const void*)>(fn("vkDestroyDescriptorSetLayout"));
    impl_->vkDestroyPipelineLayout =
        reinterpret_cast<void (*)(VkDevice, VkPipelineLayout, const void*)>(fn("vkDestroyPipelineLayout"));
    impl_->vkDestroyShaderModule =
        reinterpret_cast<void (*)(VkDevice, VkShaderModule, const void*)>(fn("vkDestroyShaderModule"));
    impl_->vkDestroyPipeline = reinterpret_cast<void (*)(VkDevice, VkPipeline, const void*)>(fn("vkDestroyPipeline"));
    impl_->vkDestroyDescriptorPool =
        reinterpret_cast<void (*)(VkDevice, VkDescriptorPool, const void*)>(fn("vkDestroyDescriptorPool"));
    impl_->vkDestroyCommandPool =
        reinterpret_cast<void (*)(VkDevice, VkCommandPool, const void*)>(fn("vkDestroyCommandPool"));
    impl_->vkDestroyFence = reinterpret_cast<void (*)(VkDevice, VkFence, const void*)>(fn("vkDestroyFence"));
    impl_->vkQueueSubmit =
        reinterpret_cast<VkResult (*)(VkQueue, uint32_t, const VkSubmitInfo*, VkFence)>(fn("vkQueueSubmit"));
    impl_->vkWaitForFences =
        reinterpret_cast<VkResult (*)(VkDevice, uint32_t, const VkFence*, VkBool32, uint64_t)>(fn("vkWaitForFences"));
    impl_->vkResetFences =
        reinterpret_cast<VkResult (*)(VkDevice, uint32_t, const VkFence*)>(fn("vkResetFences"));

    auto vkGetDeviceQueue =
        reinterpret_cast<void (*)(VkDevice, uint32_t, uint32_t, VkQueue*)>(fn("vkGetDeviceQueue"));
    auto vkCreateBuffer =
        reinterpret_cast<VkResult (*)(VkDevice, const VkBufferCreateInfo*, const void*, VkBuffer*)>(fn("vkCreateBuffer"));
    auto vkGetBufferMemoryRequirements =
        reinterpret_cast<void (*)(VkDevice, VkBuffer, VkMemoryRequirements*)>(fn("vkGetBufferMemoryRequirements"));
    auto vkAllocateMemory =
        reinterpret_cast<VkResult (*)(VkDevice, const VkMemoryAllocateInfo*, const void*, VkDeviceMemory*)>(
            fn("vkAllocateMemory"));
    auto vkBindBufferMemory =
        reinterpret_cast<VkResult (*)(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize)>(fn("vkBindBufferMemory"));
    auto vkMapMemory =
        reinterpret_cast<VkResult (*)(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, void**)>(
            fn("vkMapMemory"));
    auto vkGetBufferDeviceAddress =
        reinterpret_cast<uint64_t (*)(VkDevice, const VkBufferDeviceAddressInfo*)>(fn("vkGetBufferDeviceAddress"));
    auto vkGetMemoryHostPointerPropertiesEXT =
        reinterpret_cast<VkResult (*)(VkDevice, VkFlags, const void*, VkMemoryHostPointerPropertiesEXT*)>(
            fn("vkGetMemoryHostPointerPropertiesEXT"));
    auto vkCreateDescriptorSetLayout =
        reinterpret_cast<VkResult (*)(VkDevice, const VkDescriptorSetLayoutCreateInfo*, const void*,
                                      VkDescriptorSetLayout*)>(fn("vkCreateDescriptorSetLayout"));
    auto vkCreatePipelineLayout =
        reinterpret_cast<VkResult (*)(VkDevice, const VkPipelineLayoutCreateInfo*, const void*, VkPipelineLayout*)>(
            fn("vkCreatePipelineLayout"));
    auto vkCreateShaderModule =
        reinterpret_cast<VkResult (*)(VkDevice, const VkShaderModuleCreateInfo*, const void*, VkShaderModule*)>(
            fn("vkCreateShaderModule"));
    auto vkCreateComputePipelines =
        reinterpret_cast<VkResult (*)(VkDevice, uint64_t, uint32_t, const VkComputePipelineCreateInfo*, const void*,
                                      VkPipeline*)>(fn("vkCreateComputePipelines"));
    auto vkCreateDescriptorPool =
        reinterpret_cast<VkResult (*)(VkDevice, const VkDescriptorPoolCreateInfo*, const void*, VkDescriptorPool*)>(
            fn("vkCreateDescriptorPool"));
    auto vkAllocateDescriptorSets =
        reinterpret_cast<VkResult (*)(VkDevice, const VkDescriptorSetAllocateInfo*, VkDescriptorSet*)>(
            fn("vkAllocateDescriptorSets"));
    auto vkUpdateDescriptorSets =
        reinterpret_cast<void (*)(VkDevice, uint32_t, const VkWriteDescriptorSet*, uint32_t, const void*)>(
            fn("vkUpdateDescriptorSets"));
    auto vkCreateCommandPool =
        reinterpret_cast<VkResult (*)(VkDevice, const VkCommandPoolCreateInfo*, const void*, VkCommandPool*)>(
            fn("vkCreateCommandPool"));
    auto vkAllocateCommandBuffers =
        reinterpret_cast<VkResult (*)(VkDevice, const VkCommandBufferAllocateInfo*, VkCommandBuffer*)>(
            fn("vkAllocateCommandBuffers"));
    auto vkBeginCommandBuffer =
        reinterpret_cast<VkResult (*)(VkCommandBuffer, const VkCommandBufferBeginInfo*)>(fn("vkBeginCommandBuffer"));
    auto vkEndCommandBuffer = reinterpret_cast<VkResult (*)(VkCommandBuffer)>(fn("vkEndCommandBuffer"));
    auto vkCmdBindPipeline =
        reinterpret_cast<void (*)(VkCommandBuffer, uint32_t, VkPipeline)>(fn("vkCmdBindPipeline"));
    auto vkCmdBindDescriptorSets =
        reinterpret_cast<void (*)(VkCommandBuffer, uint32_t, VkPipelineLayout, uint32_t, uint32_t,
                                  const VkDescriptorSet*, uint32_t, const uint32_t*)>(fn("vkCmdBindDescriptorSets"));
    auto vkCmdDispatch =
        reinterpret_cast<void (*)(VkCommandBuffer, uint32_t, uint32_t, uint32_t)>(fn("vkCmdDispatch"));
    auto vkCmdPipelineBarrier =
        reinterpret_cast<void (*)(VkCommandBuffer, VkFlags, VkFlags, VkFlags, uint32_t, const VkMemoryBarrier*,
                                  uint32_t, const void*, uint32_t, const void*)>(fn("vkCmdPipelineBarrier"));
    auto vkCreateFence =
        reinterpret_cast<VkResult (*)(VkDevice, const VkFenceCreateInfo*, const void*, VkFence*)>(fn("vkCreateFence"));

    vkGetDeviceQueue(dev, comp_qf, 0, &impl_->queue);

    // 1. Zero-copy import host_arena_base via VK_EXT_external_memory_host + 64-bit BDA
    constexpr VkFlags kHostAllocBit = 0x00000080u;
    VkExternalMemoryBufferCreateInfo ext_bci{1000072000, nullptr, kHostAllocBit};
    VkBufferCreateInfo arena_bci{12, &ext_bci, 0, host_arena_bytes, 0x20u | 0x20000u, 0, 0, nullptr};
    if (vkCreateBuffer(dev, &arena_bci, nullptr, &impl_->arena_buf) != 0) {
        release();
        info = "vkCreateBuffer(host arena) failed";
        return false;
    }
    VkMemoryRequirements areq{};
    vkGetBufferMemoryRequirements(dev, impl_->arena_buf, &areq);
    VkMemoryHostPointerPropertiesEXT hprops{1000178001, nullptr, 0};
    if (vkGetMemoryHostPointerPropertiesEXT(dev, kHostAllocBit, host_arena_base, &hprops) != 0) {
        release();
        info = "vkGetMemoryHostPointerPropertiesEXT failed";
        return false;
    }
    const uint32_t valid_bits = areq.memoryTypeBits & hprops.memoryTypeBits;
    if (valid_bits == 0) {
        release();
        info = "no compatible Vulkan memory type for host arena";
        return false;
    }
    uint32_t import_mt = 0;
    for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
        if (valid_bits & (1u << i)) {
            import_mt = i;
            if (mem_props.memoryTypes[i].propertyFlags & 0x8u) break;  // prefer HOST_CACHED for read-only weights!
        }
    }
    VkImportMemoryHostPointerInfoEXT imp_info{1000178000, nullptr, kHostAllocBit, host_arena_base};
    VkMemoryAllocateFlagsInfo afi{1000060000, &imp_info, 0x2u, 0};  // VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT
    VkMemoryAllocateInfo amai{5, &afi, host_arena_bytes, import_mt};
    if (vkAllocateMemory(dev, &amai, nullptr, &impl_->arena_mem) != 0 ||
        vkBindBufferMemory(dev, impl_->arena_buf, impl_->arena_mem, 0) != 0) {
        release();
        info = "failed to zero-copy import host arena into " + dev_name;
        return false;
    }
    VkBufferDeviceAddressInfo bdai{1000244001, nullptr, impl_->arena_buf};
    impl_->arena_bda = vkGetBufferDeviceAddress(dev, &bdai);

    // 2. Allocate small coherent I/O buffers + pure DEVICE_LOCAL intermediate buffer (~256 KiB)
    auto find_coherent_mt = [&](uint32_t bits) -> uint32_t {
        for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
            if ((bits & (1u << i)) && ((mem_props.memoryTypes[i].propertyFlags & 0x6u) == 0x6u)) return i;
        }
        return 0;
    };
    auto find_dev_mt = [&](uint32_t bits) -> uint32_t {
        for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
            if ((bits & (1u << i)) && ((mem_props.memoryTypes[i].propertyFlags & 0x3u) == 0x1u)) return i;
        }
        return find_coherent_mt(bits);
    };
    auto make_buf = [&](GpuBuf& out, size_t sz, bool dev_only) -> bool {
        out.bytes = sz;
        VkBufferCreateInfo bci{12, nullptr, 0, sz, 0x20u, 0, 0, nullptr};
        if (vkCreateBuffer(dev, &bci, nullptr, &out.buf) != 0) return false;
        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(dev, out.buf, &mr);
        VkMemoryAllocateInfo mai{5, nullptr, mr.size, dev_only ? find_dev_mt(mr.memoryTypeBits) : find_coherent_mt(mr.memoryTypeBits)};
        if (vkAllocateMemory(dev, &mai, nullptr, &out.mem) != 0) return false;
        if (vkBindBufferMemory(dev, out.buf, out.mem, 0) != 0) return false;
        if (!dev_only) {
            if (vkMapMemory(dev, out.mem, 0, sz, 0, &out.mapped) != 0) return false;
            std::memset(out.mapped, 0, sz);
        }
        return true;
    };

    if (!make_buf(impl_->buf_x, kMaxBatch * 2048u * sizeof(float), false) ||
        !make_buf(impl_->buf_inter, kMaxPairs * 512u * sizeof(float), true) ||
        !make_buf(impl_->buf_y, kMaxBatch * 2048u * sizeof(float), false) ||
        !make_buf(impl_->buf_meta, sizeof(MetaPod), false)) {
        release();
        info = "failed to allocate iGPU scratch buffers";
        return false;
    }

    // 3. Pipelines & descriptors
    VkDescriptorSetLayoutBinding binds[3] = {
        {0, 7, 1, 0x20, nullptr},
        {1, 7, 1, 0x20, nullptr},
        {2, 7, 1, 0x20, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo dslci{32, nullptr, 0, 3, binds};
    VkPipelineLayoutCreateInfo plci{30, nullptr, 0, 1, &impl_->dsl, 0, nullptr};
    if (vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &impl_->dsl) != 0 ||
        vkCreatePipelineLayout(dev, &plci, nullptr, &impl_->pl) != 0) {
        release();
        info = "failed to create Vulkan pipeline layout";
        return false;
    }

    VkShaderModuleCreateInfo sm_gu_ci{16, nullptr, 0, sizeof(vk_spv::kSpvNvfp4GateUp), vk_spv::kSpvNvfp4GateUp};
    VkShaderModuleCreateInfo sm_da_ci{16, nullptr, 0, sizeof(vk_spv::kSpvNvfp4DownAccum), vk_spv::kSpvNvfp4DownAccum};
    if (vkCreateShaderModule(dev, &sm_gu_ci, nullptr, &impl_->sm_gu) != 0 ||
        vkCreateShaderModule(dev, &sm_da_ci, nullptr, &impl_->sm_da) != 0) {
        release();
        info = "failed to create SPIR-V shader modules";
        return false;
    }
    VkComputePipelineCreateInfo pgu_ci{29, nullptr, 0, {18, nullptr, 0, 0x20, impl_->sm_gu, "main", nullptr}, impl_->pl, 0, -1};
    VkComputePipelineCreateInfo pda_ci{29, nullptr, 0, {18, nullptr, 0, 0x20, impl_->sm_da, "main", nullptr}, impl_->pl, 0, -1};
    if (vkCreateComputePipelines(dev, 0, 1, &pgu_ci, nullptr, &impl_->pipe_gu) != 0 ||
        vkCreateComputePipelines(dev, 0, 1, &pda_ci, nullptr, &impl_->pipe_da) != 0) {
        release();
        info = "failed to create Vulkan compute pipelines on " + dev_name;
        return false;
    }

    VkDescriptorPoolSize dps{7, 6};
    VkDescriptorPoolCreateInfo dpci{33, nullptr, 0, 2, 1, &dps};
    VkDescriptorSetLayout dsls[2] = {impl_->dsl, impl_->dsl};
    VkDescriptorSetAllocateInfo dsai{34, nullptr, 0, 2, dsls};
    if (vkCreateDescriptorPool(dev, &dpci, nullptr, &impl_->dpool) != 0) {
        release();
        info = "failed to create descriptor pool";
        return false;
    }
    dsai.descriptorPool = impl_->dpool;
    if (vkAllocateDescriptorSets(dev, &dsai, impl_->dsets) != 0) {
        release();
        info = "failed to allocate descriptor sets";
        return false;
    }
    auto write_ds = [&](VkDescriptorSet ds, VkBuffer b0, VkBuffer b1, VkBuffer b2) {
        VkDescriptorBufferInfo bi[3] = {{b0, 0, ~0ull}, {b1, 0, ~0ull}, {b2, 0, ~0ull}};
        VkWriteDescriptorSet w[3] = {
            {35, nullptr, ds, 0, 0, 1, 7, nullptr, &bi[0], nullptr},
            {35, nullptr, ds, 1, 0, 1, 7, nullptr, &bi[1], nullptr},
            {35, nullptr, ds, 2, 0, 1, 7, nullptr, &bi[2], nullptr},
        };
        vkUpdateDescriptorSets(dev, 3, w, 0, nullptr);
    };
    write_ds(impl_->dsets[0], impl_->buf_x.buf, impl_->buf_inter.buf, impl_->buf_meta.buf);
    write_ds(impl_->dsets[1], impl_->buf_inter.buf, impl_->buf_y.buf, impl_->buf_meta.buf);

    // 4. Pre-record 64 reusable command buffers (for U = 1..64) so submit has ZERO recording overhead!
    VkCommandPoolCreateInfo cpool_ci{39, nullptr, 0, comp_qf};
    if (vkCreateCommandPool(dev, &cpool_ci, nullptr, &impl_->cpool) != 0) {
        release();
        info = "failed to create command pool";
        return false;
    }
    VkCommandBufferAllocateInfo cbai{40, nullptr, impl_->cpool, 0, kMaxUnique};
    if (vkAllocateCommandBuffers(dev, &cbai, impl_->cmds) != 0) {
        release();
        info = "failed to allocate command buffers";
        return false;
    }
    for (uint32_t u = 1u; u <= kMaxUnique; ++u) {
        VkCommandBuffer cmd = impl_->cmds[u - 1u];
        VkCommandBufferBeginInfo cbbi{42, nullptr, 0, nullptr};
        vkBeginCommandBuffer(cmd, &cbbi);
        vkCmdBindPipeline(cmd, 1, impl_->pipe_gu);
        vkCmdBindDescriptorSets(cmd, 1, impl_->pl, 0, 1, &impl_->dsets[0], 0, nullptr);
        vkCmdDispatch(cmd, 128u, u, 1u);
        VkMemoryBarrier mb{46, nullptr, 0x40u, 0x20u};  // SHADER_WRITE -> SHADER_READ
        vkCmdPipelineBarrier(cmd, 0x800u, 0x800u, 0, 1, &mb, 0, nullptr, 0, nullptr);
        vkCmdBindPipeline(cmd, 1, impl_->pipe_da);
        vkCmdBindDescriptorSets(cmd, 1, impl_->pl, 0, 1, &impl_->dsets[1], 0, nullptr);
        vkCmdDispatch(cmd, 512u, 1u, 1u);
        vkEndCommandBuffer(cmd);
    }

    VkFenceCreateInfo fci{8, nullptr, 0};
    if (vkCreateFence(dev, &fci, nullptr, &impl_->fence) != 0) {
        release();
        info = "failed to create fence";
        return false;
    }

    device_name_ = dev_name;
    ready_ = true;
    in_flight_ = false;
    char buf[256];
    std::snprintf(buf, sizeof(buf), "%s (zero-copy %.2f GiB BDA=0x%llx, mt=%u)",
                  device_name_.c_str(), static_cast<double>(host_arena_bytes) / (1024.0 * 1024.0 * 1024.0),
                  static_cast<unsigned long long>(impl_->arena_bda), import_mt);
    info = buf;
    return true;
}

void VkIgpuNvfp4::release() {
    ready_ = false;
    in_flight_ = false;
    device_name_.clear();
    if (!impl_) return;
    if (impl_->dev) {
        if (impl_->vkDeviceWaitIdle) impl_->vkDeviceWaitIdle(impl_->dev);
        auto free_buf = [&](GpuBuf& b) {
            if (b.mapped && impl_->vkUnmapMemory) impl_->vkUnmapMemory(impl_->dev, b.mem);
            if (b.buf && impl_->vkDestroyBuffer) impl_->vkDestroyBuffer(impl_->dev, b.buf, nullptr);
            if (b.mem && impl_->vkFreeMemory) impl_->vkFreeMemory(impl_->dev, b.mem, nullptr);
            b = {};
        };
        if (impl_->fence && impl_->vkDestroyFence) impl_->vkDestroyFence(impl_->dev, impl_->fence, nullptr);
        if (impl_->cpool && impl_->vkDestroyCommandPool) impl_->vkDestroyCommandPool(impl_->dev, impl_->cpool, nullptr);
        if (impl_->dpool && impl_->vkDestroyDescriptorPool) impl_->vkDestroyDescriptorPool(impl_->dev, impl_->dpool, nullptr);
        if (impl_->pipe_gu && impl_->vkDestroyPipeline) impl_->vkDestroyPipeline(impl_->dev, impl_->pipe_gu, nullptr);
        if (impl_->pipe_da && impl_->vkDestroyPipeline) impl_->vkDestroyPipeline(impl_->dev, impl_->pipe_da, nullptr);
        if (impl_->sm_gu && impl_->vkDestroyShaderModule) impl_->vkDestroyShaderModule(impl_->dev, impl_->sm_gu, nullptr);
        if (impl_->sm_da && impl_->vkDestroyShaderModule) impl_->vkDestroyShaderModule(impl_->dev, impl_->sm_da, nullptr);
        if (impl_->pl && impl_->vkDestroyPipelineLayout) impl_->vkDestroyPipelineLayout(impl_->dev, impl_->pl, nullptr);
        if (impl_->dsl && impl_->vkDestroyDescriptorSetLayout) impl_->vkDestroyDescriptorSetLayout(impl_->dev, impl_->dsl, nullptr);
        free_buf(impl_->buf_x);
        free_buf(impl_->buf_inter);
        free_buf(impl_->buf_y);
        free_buf(impl_->buf_meta);
        if (impl_->arena_buf && impl_->vkDestroyBuffer) impl_->vkDestroyBuffer(impl_->dev, impl_->arena_buf, nullptr);
        if (impl_->arena_mem && impl_->vkFreeMemory) impl_->vkFreeMemory(impl_->dev, impl_->arena_mem, nullptr);
        if (impl_->vkDestroyDevice) impl_->vkDestroyDevice(impl_->dev, nullptr);
    }
    if (impl_->inst && impl_->vkDestroyInstance) impl_->vkDestroyInstance(impl_->inst, nullptr);
    if (impl_->lib) extensa::compat::dl_close(impl_->lib);
    delete impl_;
    impl_ = nullptr;
}

bool VkIgpuNvfp4::submit_grouped_misses(const uint8_t* const* expert_host_ptrs,
                                        const uint32_t* unique_pair_off,
                                        const uint32_t* unique_pair_cnt,
                                        uint32_t num_unique,
                                        const uint32_t* pair_tok,
                                        const float* pair_w,
                                        const float* x_batch,
                                        uint32_t batch) {
    if (!ready_ || !impl_ || in_flight_) return false;
    if (num_unique == 0 || num_unique > kMaxUnique || batch == 0 || batch > kMaxBatch) return false;

    auto* meta = static_cast<MetaPod*>(impl_->buf_meta.mapped);
    uint32_t pcur = 0u;
    for (uint32_t u = 0u; u < num_unique; ++u) {
        const uint8_t* ep = expert_host_ptrs[u];
        if (ep < impl_->host_base || ep >= impl_->host_base + impl_->host_bytes) return false;
        const uint64_t off_bytes = static_cast<uint64_t>(ep - impl_->host_base);
        meta->expert_addrs[u] = impl_->arena_bda + off_bytes;
        const uint32_t cnt = unique_pair_cnt[u];
        if (pcur + cnt > kMaxPairs) return false;
        meta->uoff[u] = pcur;
        meta->ucnt[u] = cnt;
        const uint32_t src_off = unique_pair_off[u];
        for (uint32_t k = 0u; k < cnt; ++k) {
            meta->ptok[pcur + k] = pair_tok[src_off + k];
            meta->pw[pcur + k] = pair_w[src_off + k];
        }
        pcur += cnt;
    }
    meta->num_unique = num_unique;
    meta->batch = batch;

    std::memcpy(impl_->buf_x.mapped, x_batch, static_cast<size_t>(batch) * 2048u * sizeof(float));

    VkCommandBuffer cmd = impl_->cmds[num_unique - 1u];
    VkSubmitInfo si{4, nullptr, 0, nullptr, nullptr, 1, &cmd, 0, nullptr};
    if (impl_->vkResetFences(impl_->dev, 1, &impl_->fence) != 0) return false;
    if (impl_->vkQueueSubmit(impl_->queue, 1, &si, impl_->fence) != 0) return false;
    in_flight_ = true;
    return true;
}

bool VkIgpuNvfp4::wait_and_accum(float* dst_y, uint32_t batch, uint32_t hidden, bool overwrite) {
    if (!in_flight_ || !impl_) return false;
    const VkResult rc = impl_->vkWaitForFences(impl_->dev, 1, &impl_->fence, 1, ~0ull);
    in_flight_ = false;
    if (rc != 0) return false;
    const float* src = static_cast<const float*>(impl_->buf_y.mapped);
    const size_t n = static_cast<size_t>(batch) * hidden;
    if (overwrite) {
        std::memcpy(dst_y, src, n * sizeof(float));
        return true;
    }
    size_t i = 0;
#ifdef __AVX2__
    for (; i + 8u <= n; i += 8u) {
        __m256 a = _mm256_loadu_ps(dst_y + i);
        __m256 b = _mm256_loadu_ps(src + i);
        _mm256_storeu_ps(dst_y + i, _mm256_add_ps(a, b));
    }
#endif
    for (; i < n; ++i) dst_y[i] += src[i];
    return true;
}

}  // namespace extensa::ops
