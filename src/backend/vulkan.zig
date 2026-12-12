//! Vulkan compute backend via KosmicKrisp (macOS) or native Vulkan (Linux).
//! Uses SPIR-V compute shaders for GPU dispatch with subgroup reduction.
//! IQ2/IQ3/IQ1 codebook quantization types are not yet implemented (will @panic).
//!
//! The Vulkan library (libvulkan.so / libkosmickrisp.dylib) is loaded at runtime
//! via std.DynLib, no link-time dependency. If the library is not available,
//! init() returns error.VulkanNotAvailable and the caller falls back to
//! another backend.

const std = @import("std");
const builtin = @import("builtin");
const backend_mod = @import("backend.zig");
const TensorData = backend_mod.TensorData;
const KvQuantType = backend_mod.KvQuantType;
const PagedKvView = backend_mod.PagedKvView;
const kv_quant = @import("../ops/kv_quant.zig");
const math_ops = @import("../ops/math.zig");
const mlx_ops = @import("../ops/mlx.zig");
const CpuBackend = @import("cpu.zig").CpuBackend;
const config = @import("../config.zig");
const durable_file = @import("../durable_file.zig");

// ── Vulkan types (native Zig definitions) ───────────────────────

// Base types
const VkResult = c_int;
const VkBool32 = u32;
const VkDeviceSize = u64;
const VkFlags = u32;

const VK_SUCCESS: VkResult = 0;

// Handles (opaque pointers)
const VkInstance = ?*anyopaque;
const VkPhysicalDevice = ?*anyopaque;
const VkDevice = ?*anyopaque;
const VkQueue = ?*anyopaque;
const VkCommandPool = ?*anyopaque;
const VkCommandBuffer = ?*anyopaque;
const VkFence = ?*anyopaque;
const VkDescriptorPool = ?*anyopaque;
const VkDescriptorSet = ?*anyopaque;
const VkDescriptorSetLayout = ?*anyopaque;
const VkPipeline = ?*anyopaque;
const VkPipelineLayout = ?*anyopaque;
const VkPipelineCache = ?*anyopaque;
const VkShaderModule = ?*anyopaque;
const VkBuffer = ?*anyopaque;
const VkDeviceMemory = ?*anyopaque;
const VkSampler = ?*anyopaque;
const VkBufferView = ?*anyopaque;

// Structure type constants (VkStructureType values from Vulkan spec)
const VK_STRUCTURE_TYPE_APPLICATION_INFO: c_int = 0;
const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: c_int = 1;
const VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO: c_int = 2;
const VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO: c_int = 3;
const VK_STRUCTURE_TYPE_SUBMIT_INFO: c_int = 4;
const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO: c_int = 5;
const VK_STRUCTURE_TYPE_FENCE_CREATE_INFO: c_int = 8;
const VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO: c_int = 12;
const VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO: c_int = 16;
const VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO: c_int = 18;
const VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO: c_int = 29;
const VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO: c_int = 30;
const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO: c_int = 32;
const VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO: c_int = 33;
const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO: c_int = 34;
const VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET: c_int = 35;
const VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO: c_int = 39;
const VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO: c_int = 40;
const VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO: c_int = 42;

// Flag constants
const VK_QUEUE_COMPUTE_BIT: VkFlags = 2;
const VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT: VkFlags = 1;
const VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT: VkFlags = 2;
const VK_MEMORY_PROPERTY_HOST_COHERENT_BIT: VkFlags = 4;
const VK_BUFFER_USAGE_STORAGE_BUFFER_BIT: VkFlags = 0x20;
const VK_SHARING_MODE_EXCLUSIVE: c_int = 0;
const VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: c_int = 7;
const VK_SHADER_STAGE_COMPUTE_BIT: VkFlags = 0x20;
const VK_COMMAND_BUFFER_LEVEL_PRIMARY: c_int = 0;
const VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT: VkFlags = 1;
const VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT: VkFlags = 2;
const VK_PIPELINE_BIND_POINT_COMPUTE: c_int = 1;
const VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT: VkFlags = 1;
const VK_MEMORY_HEAP_DEVICE_LOCAL_BIT: VkFlags = 1;
const VK_TRUE: VkBool32 = 1;
const VK_ACCESS_SHADER_READ_BIT: VkFlags = 0x20;
const VK_ACCESS_SHADER_WRITE_BIT: VkFlags = 0x40;
const VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT: VkFlags = 0x800;

// VK_API_VERSION_1_1 = VK_MAKE_API_VERSION(0, 1, 1, 0)
const VK_API_VERSION_1_1: u32 = (0 << 29) | (1 << 22) | (1 << 12) | 0;

// ── Vulkan struct definitions (extern struct for C ABI) ─────────

const VkApplicationInfo = extern struct {
    sType: c_int = VK_STRUCTURE_TYPE_APPLICATION_INFO,
    pNext: ?*const anyopaque = null,
    pApplicationName: ?[*:0]const u8 = null,
    applicationVersion: u32 = 0,
    pEngineName: ?[*:0]const u8 = null,
    engineVersion: u32 = 0,
    apiVersion: u32 = 0,
};

const VkInstanceCreateInfo = extern struct {
    sType: c_int = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkFlags = 0,
    pApplicationInfo: ?*const VkApplicationInfo = null,
    enabledLayerCount: u32 = 0,
    ppEnabledLayerNames: ?[*]const [*:0]const u8 = null,
    enabledExtensionCount: u32 = 0,
    ppEnabledExtensionNames: ?[*]const [*:0]const u8 = null,
};

const VkDeviceQueueCreateInfo = extern struct {
    sType: c_int = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkFlags = 0,
    queueFamilyIndex: u32 = 0,
    queueCount: u32 = 0,
    pQueuePriorities: ?*const f32 = null,
};

/// VkPhysicalDeviceFeatures has 55 VkBool32 fields. We define it as a
/// fixed-size blob matching the C struct layout (55 × 4 = 220 bytes).
const VkPhysicalDeviceFeatures = extern struct {
    robustBufferAccess: VkBool32 = 0,
    fullDrawIndexUint32: VkBool32 = 0,
    imageCubeArray: VkBool32 = 0,
    independentBlend: VkBool32 = 0,
    geometryShader: VkBool32 = 0,
    tessellationShader: VkBool32 = 0,
    sampleRateShading: VkBool32 = 0,
    dualSrcBlend: VkBool32 = 0,
    logicOp: VkBool32 = 0,
    multiDrawIndirect: VkBool32 = 0,
    drawIndirectFirstInstance: VkBool32 = 0,
    depthClamp: VkBool32 = 0,
    depthBiasClamp: VkBool32 = 0,
    fillModeNonSolid: VkBool32 = 0,
    depthBounds: VkBool32 = 0,
    wideLines: VkBool32 = 0,
    largePoints: VkBool32 = 0,
    alphaToOne: VkBool32 = 0,
    multiViewport: VkBool32 = 0,
    samplerAnisotropy: VkBool32 = 0,
    textureCompressionETC2: VkBool32 = 0,
    textureCompressionASTC_LDR: VkBool32 = 0,
    textureCompressionBC: VkBool32 = 0,
    occlusionQueryPrecise: VkBool32 = 0,
    pipelineStatisticsQuery: VkBool32 = 0,
    vertexPipelineStoresAndAtomics: VkBool32 = 0,
    fragmentStoresAndAtomics: VkBool32 = 0,
    shaderTessellationAndGeometryPointSize: VkBool32 = 0,
    shaderImageGatherExtended: VkBool32 = 0,
    shaderStorageImageExtendedFormats: VkBool32 = 0,
    shaderStorageImageMultisample: VkBool32 = 0,
    shaderStorageImageReadWithoutFormat: VkBool32 = 0,
    shaderStorageImageWriteWithoutFormat: VkBool32 = 0,
    shaderUniformBufferArrayDynamicIndexing: VkBool32 = 0,
    shaderSampledImageArrayDynamicIndexing: VkBool32 = 0,
    shaderStorageBufferArrayDynamicIndexing: VkBool32 = 0,
    shaderStorageImageArrayDynamicIndexing: VkBool32 = 0,
    shaderClipDistance: VkBool32 = 0,
    shaderCullDistance: VkBool32 = 0,
    shaderFloat64: VkBool32 = 0,
    shaderInt64: VkBool32 = 0,
    shaderInt16: VkBool32 = 0,
    shaderResourceResidency: VkBool32 = 0,
    shaderResourceMinLod: VkBool32 = 0,
    sparseBinding: VkBool32 = 0,
    sparseResidencyBuffer: VkBool32 = 0,
    sparseResidencyImage2D: VkBool32 = 0,
    sparseResidencyImage3D: VkBool32 = 0,
    sparseResidency2Samples: VkBool32 = 0,
    sparseResidency4Samples: VkBool32 = 0,
    sparseResidency8Samples: VkBool32 = 0,
    sparseResidency16Samples: VkBool32 = 0,
    sparseResidencyAliased: VkBool32 = 0,
    variableMultisampleRate: VkBool32 = 0,
    inheritedQueries: VkBool32 = 0,
};

const VkDeviceCreateInfo = extern struct {
    sType: c_int = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkFlags = 0,
    queueCreateInfoCount: u32 = 0,
    pQueueCreateInfos: ?*const VkDeviceQueueCreateInfo = null,
    enabledLayerCount: u32 = 0,
    ppEnabledLayerNames: ?[*]const [*:0]const u8 = null,
    enabledExtensionCount: u32 = 0,
    ppEnabledExtensionNames: ?[*]const [*:0]const u8 = null,
    pEnabledFeatures: ?*const VkPhysicalDeviceFeatures = null,
};

const VkCommandPoolCreateInfo = extern struct {
    sType: c_int = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkFlags = 0,
    queueFamilyIndex: u32 = 0,
};

const VkCommandBufferAllocateInfo = extern struct {
    sType: c_int = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
    pNext: ?*const anyopaque = null,
    commandPool: VkCommandPool = null,
    level: c_int = 0,
    commandBufferCount: u32 = 0,
};

const VkCommandBufferBeginInfo = extern struct {
    sType: c_int = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkFlags = 0,
    pInheritanceInfo: ?*const anyopaque = null,
};

const VkMemoryBarrier = extern struct {
    sType: c_int = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
    pNext: ?*const anyopaque = null,
    srcAccessMask: VkFlags = 0,
    dstAccessMask: VkFlags = 0,
};

const VK_STRUCTURE_TYPE_MEMORY_BARRIER: c_int = 46;

const VkFenceCreateInfo = extern struct {
    sType: c_int = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkFlags = 0,
};

const VkDescriptorPoolSize = extern struct {
    type: c_int = 0,
    descriptorCount: u32 = 0,
};

const VkDescriptorPoolCreateInfo = extern struct {
    sType: c_int = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkFlags = 0,
    maxSets: u32 = 0,
    poolSizeCount: u32 = 0,
    pPoolSizes: ?[*]const VkDescriptorPoolSize = null,
};

const VkDescriptorSetAllocateInfo = extern struct {
    sType: c_int = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
    pNext: ?*const anyopaque = null,
    descriptorPool: VkDescriptorPool = null,
    descriptorSetCount: u32 = 0,
    pSetLayouts: ?*const VkDescriptorSetLayout = null,
};

const VkDescriptorSetLayoutBinding = extern struct {
    binding: u32 = 0,
    descriptorType: c_int = 0,
    descriptorCount: u32 = 0,
    stageFlags: VkFlags = 0,
    pImmutableSamplers: ?*const VkSampler = null,
};

const VkDescriptorSetLayoutCreateInfo = extern struct {
    sType: c_int = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkFlags = 0,
    bindingCount: u32 = 0,
    pBindings: ?[*]const VkDescriptorSetLayoutBinding = null,
};

const VkPushConstantRange = extern struct {
    stageFlags: VkFlags = 0,
    offset: u32 = 0,
    size: u32 = 0,
};

const VkPipelineLayoutCreateInfo = extern struct {
    sType: c_int = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkFlags = 0,
    setLayoutCount: u32 = 0,
    pSetLayouts: ?*const VkDescriptorSetLayout = null,
    pushConstantRangeCount: u32 = 0,
    pPushConstantRanges: ?*const VkPushConstantRange = null,
};

const VkSpecializationInfo = extern struct {
    mapEntryCount: u32 = 0,
    pMapEntries: ?*const anyopaque = null,
    dataSize: usize = 0,
    pData: ?*const anyopaque = null,
};

const VkPipelineShaderStageCreateInfo = extern struct {
    sType: c_int = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkFlags = 0,
    stage: VkFlags = 0,
    module: VkShaderModule = null,
    pName: ?[*:0]const u8 = null,
    pSpecializationInfo: ?*const VkSpecializationInfo = null,
};

const VkComputePipelineCreateInfo = extern struct {
    sType: c_int = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkFlags = 0,
    stage: VkPipelineShaderStageCreateInfo = .{},
    layout: VkPipelineLayout = null,
    basePipelineHandle: VkPipeline = null,
    basePipelineIndex: i32 = 0,
};

const VkShaderModuleCreateInfo = extern struct {
    sType: c_int = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkFlags = 0,
    codeSize: usize = 0,
    pCode: ?*const u32 = null,
};

const VkBufferCreateInfo = extern struct {
    sType: c_int = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkFlags = 0,
    size: VkDeviceSize = 0,
    usage: VkFlags = 0,
    sharingMode: c_int = 0,
    queueFamilyIndexCount: u32 = 0,
    pQueueFamilyIndices: ?*const u32 = null,
};

const VkMemoryRequirements = extern struct {
    size: VkDeviceSize = 0,
    alignment: VkDeviceSize = 0,
    memoryTypeBits: u32 = 0,
};

const VkMemoryAllocateInfo = extern struct {
    sType: c_int = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
    pNext: ?*const anyopaque = null,
    allocationSize: VkDeviceSize = 0,
    memoryTypeIndex: u32 = 0,
};

const VkMemoryType = extern struct {
    propertyFlags: VkFlags = 0,
    heapIndex: u32 = 0,
};

const VkMemoryHeap = extern struct {
    size: VkDeviceSize = 0,
    flags: VkFlags = 0,
};

const VkPhysicalDeviceMemoryProperties = extern struct {
    memoryTypeCount: u32 = 0,
    memoryTypes: [32]VkMemoryType = @splat(.{}),
    memoryHeapCount: u32 = 0,
    memoryHeaps: [16]VkMemoryHeap = @splat(.{}),
};

const VkQueueFamilyProperties = extern struct {
    queueFlags: VkFlags = 0,
    queueCount: u32 = 0,
    timestampValidBits: u32 = 0,
    minImageTransferGranularity: extern struct {
        width: u32 = 0,
        height: u32 = 0,
        depth: u32 = 0,
    } = .{},
};

const VkDescriptorBufferInfo = extern struct {
    buffer: VkBuffer = null,
    offset: VkDeviceSize = 0,
    range: VkDeviceSize = 0,
};

const VkWriteDescriptorSet = extern struct {
    sType: c_int = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
    pNext: ?*const anyopaque = null,
    dstSet: VkDescriptorSet = null,
    dstBinding: u32 = 0,
    dstArrayElement: u32 = 0,
    descriptorCount: u32 = 0,
    descriptorType: c_int = 0,
    pImageInfo: ?*const anyopaque = null,
    pBufferInfo: ?*const VkDescriptorBufferInfo = null,
    pTexelBufferView: ?*const VkBufferView = null,
};

const VkSubmitInfo = extern struct {
    sType: c_int = VK_STRUCTURE_TYPE_SUBMIT_INFO,
    pNext: ?*const anyopaque = null,
    waitSemaphoreCount: u32 = 0,
    pWaitSemaphores: ?*const anyopaque = null,
    pWaitDstStageMask: ?*const VkFlags = null,
    commandBufferCount: u32 = 0,
    pCommandBuffers: ?*const VkCommandBuffer = null,
    signalSemaphoreCount: u32 = 0,
    pSignalSemaphores: ?*const anyopaque = null,
};

/// VkPhysicalDeviceProperties, device name, type, API/driver version, limits.
/// VkPhysicalDeviceLimits (504 bytes) and VkPhysicalDeviceSparseProperties (20 bytes)
/// are defined as opaque blobs since we only need the header fields.
const VkPhysicalDeviceProperties = extern struct {
    apiVersion: u32,
    driverVersion: u32,
    vendorID: u32,
    deviceID: u32,
    deviceType: c_int,
    deviceName: [256]u8,
    pipelineCacheUUID: [16]u8,
    limits: [504]u8 align(8), // VkPhysicalDeviceLimits, 8-aligned (holds VkDeviceSize) at offset 296
    sparseProperties: [20]u8, // VkPhysicalDeviceSparseProperties
};

/// sizeof(VkPhysicalDeviceProperties) on 64-bit targets; the driver writes this many bytes.
const vk_physical_device_properties_size: usize = 824;
comptime {
    std.debug.assert(@sizeOf(VkPhysicalDeviceProperties) == vk_physical_device_properties_size);
}

// ── Vulkan function pointer types ───────────────────────────────

const FnCreateInstance = *const fn (*const VkInstanceCreateInfo, ?*const anyopaque, *VkInstance) callconv(.c) VkResult;
const FnDestroyInstance = *const fn (VkInstance, ?*const anyopaque) callconv(.c) void;
const FnEnumeratePhysicalDevices = *const fn (VkInstance, *u32, ?[*]VkPhysicalDevice) callconv(.c) VkResult;
const FnGetPhysicalDeviceQueueFamilyProperties = *const fn (VkPhysicalDevice, *u32, ?[*]VkQueueFamilyProperties) callconv(.c) void;
const FnGetPhysicalDeviceMemoryProperties = *const fn (VkPhysicalDevice, *VkPhysicalDeviceMemoryProperties) callconv(.c) void;
const FnGetPhysicalDeviceProperties = *const fn (VkPhysicalDevice, *VkPhysicalDeviceProperties) callconv(.c) void;
const FnCreateDevice = *const fn (VkPhysicalDevice, *const VkDeviceCreateInfo, ?*const anyopaque, *VkDevice) callconv(.c) VkResult;
const FnDestroyDevice = *const fn (VkDevice, ?*const anyopaque) callconv(.c) void;
const FnGetDeviceQueue = *const fn (VkDevice, u32, u32, *VkQueue) callconv(.c) void;
const FnDeviceWaitIdle = *const fn (VkDevice) callconv(.c) VkResult;

const FnCreateCommandPool = *const fn (VkDevice, *const VkCommandPoolCreateInfo, ?*const anyopaque, *VkCommandPool) callconv(.c) VkResult;
const FnDestroyCommandPool = *const fn (VkDevice, VkCommandPool, ?*const anyopaque) callconv(.c) void;
const FnAllocateCommandBuffers = *const fn (VkDevice, *const VkCommandBufferAllocateInfo, *VkCommandBuffer) callconv(.c) VkResult;
const FnResetCommandBuffer = *const fn (VkCommandBuffer, VkFlags) callconv(.c) VkResult;
const FnBeginCommandBuffer = *const fn (VkCommandBuffer, *const VkCommandBufferBeginInfo) callconv(.c) VkResult;
const FnEndCommandBuffer = *const fn (VkCommandBuffer) callconv(.c) VkResult;

const FnCreateFence = *const fn (VkDevice, *const VkFenceCreateInfo, ?*const anyopaque, *VkFence) callconv(.c) VkResult;
const FnDestroyFence = *const fn (VkDevice, VkFence, ?*const anyopaque) callconv(.c) void;
const FnResetFences = *const fn (VkDevice, u32, *const VkFence) callconv(.c) VkResult;
const FnWaitForFences = *const fn (VkDevice, u32, *const VkFence, VkBool32, u64) callconv(.c) VkResult;

const FnQueueSubmit = *const fn (VkQueue, u32, *const VkSubmitInfo, VkFence) callconv(.c) VkResult;

const FnCreateDescriptorPool = *const fn (VkDevice, *const VkDescriptorPoolCreateInfo, ?*const anyopaque, *VkDescriptorPool) callconv(.c) VkResult;
const FnDestroyDescriptorPool = *const fn (VkDevice, VkDescriptorPool, ?*const anyopaque) callconv(.c) void;
const FnAllocateDescriptorSets = *const fn (VkDevice, *const VkDescriptorSetAllocateInfo, *VkDescriptorSet) callconv(.c) VkResult;
const FnFreeDescriptorSets = *const fn (VkDevice, VkDescriptorPool, u32, *const VkDescriptorSet) callconv(.c) VkResult;
const FnResetDescriptorPool = *const fn (VkDevice, VkDescriptorPool, VkFlags) callconv(.c) VkResult;
const FnUpdateDescriptorSets = *const fn (VkDevice, u32, [*]const VkWriteDescriptorSet, u32, ?*const anyopaque) callconv(.c) void;

const FnCreateDescriptorSetLayout = *const fn (VkDevice, *const VkDescriptorSetLayoutCreateInfo, ?*const anyopaque, *VkDescriptorSetLayout) callconv(.c) VkResult;
const FnDestroyDescriptorSetLayout = *const fn (VkDevice, VkDescriptorSetLayout, ?*const anyopaque) callconv(.c) void;

const FnCreatePipelineLayout = *const fn (VkDevice, *const VkPipelineLayoutCreateInfo, ?*const anyopaque, *VkPipelineLayout) callconv(.c) VkResult;
const FnDestroyPipelineLayout = *const fn (VkDevice, VkPipelineLayout, ?*const anyopaque) callconv(.c) void;

const FnCreateComputePipelines = *const fn (VkDevice, VkPipelineCache, u32, *const VkComputePipelineCreateInfo, ?*const anyopaque, *VkPipeline) callconv(.c) VkResult;
const FnDestroyPipeline = *const fn (VkDevice, VkPipeline, ?*const anyopaque) callconv(.c) void;
const VkPipelineCacheCreateInfo = extern struct {
    sType: u32 = 0x0000_0011,
    pNext: ?*anyopaque = null,
    flags: u32 = 0,
    initialDataSize: usize = 0,
    pInitialData: ?*const anyopaque = null,
};
const FnCreatePipelineCache = *const fn (VkDevice, *const VkPipelineCacheCreateInfo, ?*const anyopaque, *VkPipelineCache) callconv(.c) VkResult;
const FnGetPipelineCacheData = *const fn (VkDevice, VkPipelineCache, *usize, ?*anyopaque) callconv(.c) VkResult;
const FnDestroyPipelineCache = *const fn (VkDevice, VkPipelineCache, ?*const anyopaque) callconv(.c) void;

const FnCreateShaderModule = *const fn (VkDevice, *const VkShaderModuleCreateInfo, ?*const anyopaque, *VkShaderModule) callconv(.c) VkResult;
const FnDestroyShaderModule = *const fn (VkDevice, VkShaderModule, ?*const anyopaque) callconv(.c) void;

const FnCreateBuffer = *const fn (VkDevice, *const VkBufferCreateInfo, ?*const anyopaque, *VkBuffer) callconv(.c) VkResult;
const FnDestroyBuffer = *const fn (VkDevice, VkBuffer, ?*const anyopaque) callconv(.c) void;
const FnGetBufferMemoryRequirements = *const fn (VkDevice, VkBuffer, *VkMemoryRequirements) callconv(.c) void;

const FnAllocateMemory = *const fn (VkDevice, *const VkMemoryAllocateInfo, ?*const anyopaque, *VkDeviceMemory) callconv(.c) VkResult;
const FnFreeMemory = *const fn (VkDevice, VkDeviceMemory, ?*const anyopaque) callconv(.c) void;
const FnBindBufferMemory = *const fn (VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize) callconv(.c) VkResult;
const FnMapMemory = *const fn (VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, *?*anyopaque) callconv(.c) VkResult;
const FnUnmapMemory = *const fn (VkDevice, VkDeviceMemory) callconv(.c) void;

// Pipeline cache helpers: load/save <cacheDir>/agave/vk_pipeline_cache.bin
// via POSIX. cacheDir is absolute $XDG_CACHE_HOME, else ~/Library/Caches
// on macOS, else ~/.cache (src/config.zig).
fn vkCachePath(buf: *[512]u8) ?[]u8 {
    var cache_buf: [256]u8 = undefined;
    const base = config.cacheDir(&cache_buf) orelse return null;
    return config.joinPath(buf, base, "agave/vk_pipeline_cache.bin");
}

fn mkdirParents(path: []const u8) void {
    var buf: [512:0]u8 = undefined;
    if (path.len == 0 or path.len >= buf.len) return;
    @memcpy(buf[0..path.len], path);
    buf[path.len] = 0;
    var i: usize = if (path[0] == '/') 1 else 0;
    while (i <= path.len) : (i += 1) {
        if (i != path.len and path[i] != '/') continue;
        buf[i] = 0;
        _ = std.c.mkdir(@ptrCast(buf[0..i :0]), 0o755);
        if (i < path.len) buf[i] = '/';
    }
}

fn loadVkCacheFile(allocator: std.mem.Allocator) ?[]u8 {
    var path_buf: [512]u8 = undefined;
    const path = vkCachePath(&path_buf) orelse return null;
    const P = std.posix;
    const fd = P.openat(P.AT.FDCWD, path, .{}, 0) catch return null;
    defer _ = if (comptime builtin.target.os.tag == .linux) P.system.close(fd) else std.c.close(fd);
    const file_size: usize = blk: {
        if (comptime builtin.target.os.tag == .linux) {
            var buf: std.os.linux.Statx = undefined;
            const rc = std.os.linux.statx(fd, @ptrCast(""), std.os.linux.AT.EMPTY_PATH, std.os.linux.STATX{ .SIZE = true }, &buf);
            if (rc != 0) return null;
            break :blk @intCast(buf.size);
        } else {
            var s: std.c.Stat = undefined;
            if (std.c.fstat(fd, &s) != 0) return null;
            if (s.size <= 0) return null;
            break :blk @intCast(s.size);
        }
    };
    if (file_size == 0) return null;
    const size: usize = file_size;
    const buf = allocator.alloc(u8, size) catch return null;
    var off: usize = 0;
    while (off < size) {
        const n = P.read(fd, buf[off..]) catch break;
        if (n == 0) break;
        off += n;
    }
    return if (off == size) buf else {
        allocator.free(buf);
        return null;
    };
}
fn saveVkCacheFile(data: []const u8) void {
    var path_buf: [512]u8 = undefined;
    const path = vkCachePath(&path_buf) orelse return;
    mkdirParents(std.Io.Dir.path.dirname(path) orelse return);
    // Atomic replace: a crash mid-write must not truncate a previously good cache.
    durable_file.replace(path, data) catch |err| {
        std.log.warn("Vulkan pipeline cache save failed ({s}): {}", .{ path, err });
    };
}

const FnCmdBindPipeline = *const fn (VkCommandBuffer, c_int, VkPipeline) callconv(.c) void;
const FnCmdBindDescriptorSets = *const fn (VkCommandBuffer, c_int, VkPipelineLayout, u32, u32, *const VkDescriptorSet, u32, ?*const u32) callconv(.c) void;
const FnCmdPushConstants = *const fn (VkCommandBuffer, VkPipelineLayout, VkFlags, u32, u32, [*]const u8) callconv(.c) void;
const FnCmdDispatch = *const fn (VkCommandBuffer, u32, u32, u32) callconv(.c) void;
const FnCmdPipelineBarrier = *const fn (VkCommandBuffer, VkFlags, VkFlags, VkFlags, u32, ?*const VkMemoryBarrier, u32, ?*const anyopaque, u32, ?*const anyopaque) callconv(.c) void;
const FnCmdPushDescriptorSet = *const fn (VkCommandBuffer, c_int, VkPipelineLayout, u32, u32, [*]const VkWriteDescriptorSet) callconv(.c) void;

// ── Library name ────────────────────────────────────────────────

const vk_lib_name = switch (builtin.target.os.tag) {
    .macos => "libvulkan.1.dylib",
    .linux => "libvulkan.so.1",
    .windows => "vulkan-1.dll",
    else => "libvulkan.so",
};

// ── Embedded SPIR-V shaders ─────────────────────────────────────

// Elementwise
const spv_silu = @embedFile("kernels/vulkan/silu.spv");
const spv_gelu = @embedFile("kernels/vulkan/gelu.spv");
const spv_add = @embedFile("kernels/vulkan/add.spv");
const spv_mul = @embedFile("kernels/vulkan/mul.spv");
const spv_silu_mul = @embedFile("kernels/vulkan/silu_mul.spv");
const spv_gelu_mul = @embedFile("kernels/vulkan/gelu_mul.spv");
const spv_sigmoid_mul = @embedFile("kernels/vulkan/sigmoid_mul.spv");
const spv_deinterleave = @embedFile("kernels/vulkan/deinterleave.spv");
const spv_split_qgate = @embedFile("kernels/vulkan/split_qgate.spv");

// Fused
const spv_add_scaled = @embedFile("kernels/vulkan/add_scaled.spv");
const spv_add_rms_norm = @embedFile("kernels/vulkan/add_rms_norm.spv");
const spv_rms_norm_add = @embedFile("kernels/vulkan/rms_norm_add.spv");

// Normalization
const spv_rms_norm = @embedFile("kernels/vulkan/rms_norm.spv");
const spv_rms_norm_multi = @embedFile("kernels/vulkan/rms_norm_multi.spv");
const spv_softmax = @embedFile("kernels/vulkan/softmax.spv");
const spv_l2_norm = @embedFile("kernels/vulkan/l2_norm.spv");

// Position
const spv_rope = @embedFile("kernels/vulkan/rope.spv");

// GEMV
const spv_gemv_f32 = @embedFile("kernels/vulkan/gemv_f32.spv");
const spv_gemv_q8_0 = @embedFile("kernels/vulkan/gemv_q8_0.spv");
const spv_gemv_q4_0 = @embedFile("kernels/vulkan/gemv_q4_0.spv");
const spv_gemv_q4_1 = @embedFile("kernels/vulkan/gemv_q4_1.spv");
const spv_gemv_q5_0 = @embedFile("kernels/vulkan/gemv_q5_0.spv");
const spv_gemv_q2_k = @embedFile("kernels/vulkan/gemv_q2_k.spv");
const spv_gemv_q3_k = @embedFile("kernels/vulkan/gemv_q3_k.spv");
const spv_gemv_iq4_nl = @embedFile("kernels/vulkan/gemv_iq4_nl.spv");
const spv_gemv_iq4_xs = @embedFile("kernels/vulkan/gemv_iq4_xs.spv");
const spv_gemv_bf16 = @embedFile("kernels/vulkan/gemv_bf16.spv");
const spv_gemv_f16 = @embedFile("kernels/vulkan/gemv_f16.spv");
const spv_gemv_q4_k = @embedFile("kernels/vulkan/gemv_q4_k.spv");
const spv_gemv_q5_k = @embedFile("kernels/vulkan/gemv_q5_k.spv");
const spv_gemv_q6_k = @embedFile("kernels/vulkan/gemv_q6_k.spv");
const spv_gemv_fp8_e4m3 = @embedFile("kernels/vulkan/gemv_fp8_e4m3.spv");
const spv_gemv_fp8_e5m2 = @embedFile("kernels/vulkan/gemv_fp8_e5m2.spv");
const spv_gemv_t_q8_0 = @embedFile("kernels/vulkan/gemv_t_q8_0.spv");
const spv_gemv_nvfp4_st = @embedFile("kernels/vulkan/gemv_nvfp4_st.spv");
const spv_gemv_mlx_q4 = @embedFile("kernels/vulkan/gemv_mlx_q4.spv");
const spv_gemv_mxfp4_st = @embedFile("kernels/vulkan/gemv_mxfp4_st.spv");
const spv_gemv_gptq = @embedFile("kernels/vulkan/gemv_gptq.spv");
const spv_gemv_awq = @embedFile("kernels/vulkan/gemv_awq.spv");
const spv_gemv_hqq = @embedFile("kernels/vulkan/gemv_hqq.spv");
const spv_gemv_tq1_0 = @embedFile("kernels/vulkan/gemv_tq1_0.spv");
const spv_gemv_tq2_0 = @embedFile("kernels/vulkan/gemv_tq2_0.spv");

// DeltaNet SSM
const spv_deltanet = @embedFile("kernels/vulkan/deltanet_recurrence.spv");
const spv_sdpa_tree = @embedFile("kernels/vulkan/sdpa_tree.spv");

// Attention
const spv_sdpa = @embedFile("kernels/vulkan/sdpa.spv");
const spv_sdpa_turbo = @embedFile("kernels/vulkan/sdpa_turbo.spv");
const spv_sdpa_paged = @embedFile("kernels/vulkan/sdpa_paged.spv");

// Embedding
const spv_embedding = @embedFile("kernels/vulkan/embedding.spv");

// SSM (State Space Model)
const spv_conv1d = @embedFile("kernels/vulkan/conv1d.spv");

// ── Tuning constants ─────────────────────────────────────────────

/// Maximum number of physical devices to enumerate.
const max_physical_devices: u32 = 8;

/// Maximum number of queue families to query.
const max_queue_families: u32 = 16;

/// Maximum descriptor sets / descriptor count for the descriptor pool.
const max_descriptor_sets: u32 = 512;
const max_descriptors: u32 = max_descriptor_sets * 4;

/// Workgroup size for all compute shaders.
const workgroup_size: u32 = 256;
/// Vulkan spec minimum maxComputeWorkGroupCount[0]. One-workgroup-per-row GEMV
/// for Qwen3.8-27B vocab (248320) exceeds this; dispatch() uses a 2D grid.
const max_workgroups_per_dim: u32 = 65535;
/// Elements one elementwise dispatch covers at `max_workgroups_per_dim`
/// groups of `workgroup_size` threads. Elementwise shaders index only
/// `gl_GlobalInvocationID.x`, so one dispatch past this bound drops the
/// tail; host code chunks at this size (see `chunkCount`).
const max_elems_per_dispatch: usize = max_workgroups_per_dim * workgroup_size;

/// Number of elementwise dispatches needed for `n` elements.
fn chunkCount(n: usize) usize {
    return @divCeil(n, max_elems_per_dispatch);
}
/// KosmicKrisp SIGSEGVs in vkCreateComputePipelines when a disk pipeline
/// cache from a prior run is replayed (seen after MXFP4 push-constant change).
const persist_pipeline_cache = builtin.target.os.tag != .macos;

/// Maximum sequence length for the fused SDPA kernel (limited by shared memory).
const sdpa_max_seq_len: usize = 4096;

/// Maximum per-head dimension for the fused SDPA kernel.
const sdpa_max_head_dim: usize = 256;

/// Upper bound on DeltaNet value heads, shared with the CPU kernel.
const max_deltanet_v_heads = @import("kernels/cpu/deltanet.zig").max_deltanet_v_heads;

/// Bias bound by causalConv1dSilu when the layer has none. Module-level so the
/// address `getOrUpload` caches stays valid for the process lifetime.
const conv_missing_bias_zero: f32 = 0;

/// MXFP4 push constants: n, k, gs, scale_fmt.
const mxfp4_push_bytes: u32 = 16;
/// Minimum MXFP4 group size (8 nibbles = one u32 word).
const mxfp4_min_group_size: u32 = 8;
/// scale_fmt push value: NVIDIA/GGUF FP8 E4M3.
const mxfp4_scale_e4m3: u32 = 0;
/// scale_fmt push value: OCP / MLX expert E8M0.
const mxfp4_scale_e8m0: u32 = 1;

// ── Backend struct ───────────────────────────────────────────────

/// Vulkan GPU backend, SPIR-V compute shaders with dynamic library loading.
pub const VulkanBackend = struct {
    instance: VkInstance = null,
    phys_device: VkPhysicalDevice = null,
    device: VkDevice = null,
    queue: VkQueue = null,
    queue_family: u32 = 0,
    cmd_pool: VkCommandPool = null,
    cmd_buf: VkCommandBuffer = null,
    fence: VkFence = null,
    desc_pool: VkDescriptorPool = null,
    cmd_recording: bool = false,
    // Persistent staging for paged SDPA (avoids per-call page_allocator alloc/free)
    sdpa_flat_keys: ?[]f32 = null,
    sdpa_flat_vals: ?[]f32 = null,

    // Elementwise pipelines
    pipe_silu: PipelineInfo = .{},
    pipe_gelu: PipelineInfo = .{},
    pipe_add: PipelineInfo = .{},
    pipe_mul: PipelineInfo = .{},
    pipe_silu_mul: PipelineInfo = .{},
    pipe_gelu_mul: PipelineInfo = .{},
    pipe_sigmoid_mul: PipelineInfo = .{},
    pipe_deinterleave: PipelineInfo = .{},
    pipe_split_qgate: PipelineInfo = .{},
    pipe_add_scaled: PipelineInfo = .{},
    pipe_add_rms_norm: PipelineInfo = .{},
    pipe_rms_norm_add: PipelineInfo = .{},

    // Normalization pipelines
    pipe_rms_norm: PipelineInfo = .{},
    pipe_rms_norm_multi: PipelineInfo = .{},
    pipe_softmax: PipelineInfo = .{},
    pipe_l2_norm: PipelineInfo = .{},

    // Position pipelines
    pipe_rope: PipelineInfo = .{},

    // GEMV pipelines
    pipe_gemv_f32: PipelineInfo = .{},
    pipe_gemv_q8_0: PipelineInfo = .{},
    pipe_gemv_q4_0: PipelineInfo = .{},
    pipe_gemv_q4_1: PipelineInfo = .{},
    pipe_gemv_q5_0: PipelineInfo = .{},
    pipe_gemv_q2_k: PipelineInfo = .{},
    pipe_gemv_q3_k: PipelineInfo = .{},
    pipe_gemv_iq4_nl: PipelineInfo = .{},
    pipe_gemv_iq4_xs: PipelineInfo = .{},
    pipe_gemv_bf16: PipelineInfo = .{},
    pipe_gemv_f16: PipelineInfo = .{},
    pipe_gemv_q4_k: PipelineInfo = .{},
    pipe_gemv_q5_k: PipelineInfo = .{},
    pipe_gemv_q6_k: PipelineInfo = .{},
    pipe_gemv_fp8_e4m3: PipelineInfo = .{},
    pipe_gemv_fp8_e5m2: PipelineInfo = .{},
    pipe_gemv_t_q8_0: PipelineInfo = .{},
    pipe_gemv_nvfp4_st: PipelineInfo = .{},
    pipe_gemv_mlx_q4: PipelineInfo = .{},
    pipe_gemv_mxfp4_st: PipelineInfo = .{},
    pipe_gemv_gptq: PipelineInfo = .{},
    pipe_gemv_awq: PipelineInfo = .{},
    pipe_gemv_hqq: PipelineInfo = .{},
    pipe_gemv_tq1_0: PipelineInfo = .{},
    pipe_gemv_tq2_0: PipelineInfo = .{},

    // Attention pipelines
    pipe_sdpa: PipelineInfo = .{},
    pipe_sdpa_turbo: PipelineInfo = .{},
    pipe_sdpa_paged: PipelineInfo = .{},

    // Embedding pipeline
    pipe_embedding: PipelineInfo = .{},

    // SSM (State Space Model) pipelines
    pipe_conv1d: PipelineInfo = .{},
    pipe_deltanet: PipelineInfo = .{},
    pipe_sdpa_tree: PipelineInfo = .{},

    /// Device name retrieved from VkPhysicalDeviceProperties (e.g., "Apple M4 Pro").
    device_name: [256]u8 = undefined,
    device_name_len: usize = 0,

    /// Total device-local VRAM in bytes (sum of all device-local heaps).
    total_vram: usize = 0,

    /// Vulkan API version reported by the device (e.g., VK_API_VERSION_1_3).
    api_version: u32 = 0,

    /// Pre-formatted driver version string (e.g., "Vulkan 1.3 / driver
    /// 0x1234ABCD`). The API version alone is not a key: a driver update
    /// that keeps the API version must still read as a new baseline.
    vk_ver_str: [24]u8 = @splat(0),

    // Memory type index for host-visible coherent memory
    host_mem_type: u32 = 0,

    /// Allocator for internal data structures (buffer cache).
    allocator: std.mem.Allocator = undefined,

    /// Activation cache: GPU copies of host activation buffers with dirty/stale tracking.
    /// Eliminates redundant upload/download between consecutive GPU ops on the same data.
    act_cache: std.AutoHashMap(usize, ActBuf) = undefined,

    /// Cache of GPU buffers keyed by host pointer address.
    /// Used for immutable data (mmap'd weights, norm weights). Buffer is
    /// created and uploaded once on first use, then reused on subsequent calls.
    /// This eliminates re-uploading gigabytes of weight data per token.
    buf_cache: std.AutoHashMap(usize, CachedBuf) = undefined,
    /// Byte cap on `buf_cache` plus the scratch its eviction list is written
    /// into. Null until `setWeightBudget`; unbounded until then.
    weight_budget: ?backend_mod.WeightBudget = null,
    /// Freed weight buffers, kept for the next admit of the same size. Only
    /// live alongside a budget: without eviction nothing is ever released.
    buffer_pool: ?backend_mod.BufferPool(VkBuf) = null,
    evict_scratch: [backend_mod.max_weight_evictions]usize = undefined,
    budget_allocator: std.mem.Allocator = undefined,

    // Dynamic library handle
    lib: std.DynLib = undefined,

    // Vulkan function pointers (loaded from libvulkan / libkosmickrisp)
    vkDestroyInstance: FnDestroyInstance = undefined,
    vkEnumeratePhysicalDevices: FnEnumeratePhysicalDevices = undefined,
    vkGetPhysicalDeviceQueueFamilyProperties: FnGetPhysicalDeviceQueueFamilyProperties = undefined,
    vkGetPhysicalDeviceMemoryProperties: FnGetPhysicalDeviceMemoryProperties = undefined,
    vkCreateDevice: FnCreateDevice = undefined,
    vkDestroyDevice: FnDestroyDevice = undefined,
    vkGetDeviceQueue: FnGetDeviceQueue = undefined,
    vkDeviceWaitIdle: FnDeviceWaitIdle = undefined,
    vkCreateCommandPool: FnCreateCommandPool = undefined,
    vkDestroyCommandPool: FnDestroyCommandPool = undefined,
    vkAllocateCommandBuffers: FnAllocateCommandBuffers = undefined,
    vkResetCommandBuffer: FnResetCommandBuffer = undefined,
    vkBeginCommandBuffer: FnBeginCommandBuffer = undefined,
    vkEndCommandBuffer: FnEndCommandBuffer = undefined,
    vkCreateFence: FnCreateFence = undefined,
    vkDestroyFence: FnDestroyFence = undefined,
    vkResetFences: FnResetFences = undefined,
    vkWaitForFences: FnWaitForFences = undefined,
    vkQueueSubmit: FnQueueSubmit = undefined,
    vkCreateDescriptorPool: FnCreateDescriptorPool = undefined,
    vkDestroyDescriptorPool: FnDestroyDescriptorPool = undefined,
    vkAllocateDescriptorSets: FnAllocateDescriptorSets = undefined,
    vkFreeDescriptorSets: FnFreeDescriptorSets = undefined,
    vkResetDescriptorPool: FnResetDescriptorPool = undefined,
    vkUpdateDescriptorSets: FnUpdateDescriptorSets = undefined,
    vkCreateDescriptorSetLayout: FnCreateDescriptorSetLayout = undefined,
    vkDestroyDescriptorSetLayout: FnDestroyDescriptorSetLayout = undefined,
    vkCreatePipelineLayout: FnCreatePipelineLayout = undefined,
    vkDestroyPipelineLayout: FnDestroyPipelineLayout = undefined,
    vkCreateComputePipelines: FnCreateComputePipelines = undefined,
    vkDestroyPipeline: FnDestroyPipeline = undefined,
    vkCreatePipelineCache: ?FnCreatePipelineCache = null,
    vkGetPipelineCacheData: ?FnGetPipelineCacheData = null,
    vkDestroyPipelineCache: ?FnDestroyPipelineCache = null,
    pipeline_cache: VkPipelineCache = null,
    vkCreateShaderModule: FnCreateShaderModule = undefined,
    vkDestroyShaderModule: FnDestroyShaderModule = undefined,
    vkCreateBuffer: FnCreateBuffer = undefined,
    vkDestroyBuffer: FnDestroyBuffer = undefined,
    vkGetBufferMemoryRequirements: FnGetBufferMemoryRequirements = undefined,
    vkAllocateMemory: FnAllocateMemory = undefined,
    vkFreeMemory: FnFreeMemory = undefined,
    vkBindBufferMemory: FnBindBufferMemory = undefined,
    vkMapMemory: FnMapMemory = undefined,
    vkUnmapMemory: FnUnmapMemory = undefined,
    vkCmdBindPipeline: FnCmdBindPipeline = undefined,
    vkCmdBindDescriptorSets: FnCmdBindDescriptorSets = undefined,
    vkCmdPushConstants: FnCmdPushConstants = undefined,
    vkCmdDispatch: FnCmdDispatch = undefined,
    vkCmdPipelineBarrier: FnCmdPipelineBarrier = undefined,
    vkCmdPushDescriptorSet: ?FnCmdPushDescriptorSet = null,

    // Activation buffer pool
    act_pool: [act_pool_capacity]PoolEntry = @splat(.{}),
    act_pool_count: u32 = 0,

    /// Number of SPIR-V compute pipelines compiled at init.
    pub const n_pipelines: u32 = 49;

    /// Library name loaded via dlopen at init.
    pub const lib_name = vk_lib_name;

    const CachedBuf = struct {
        vk_buf: VkBuf,
        size: usize,
    };

    const BufState = enum { clean, dirty, stale };

    const ActBuf = struct {
        vk_buf: VkBuf,
        size: usize,
        state: BufState,
    };

    /// Pool of reusable activation buffers to avoid per-op vkAllocateMemory/vkFreeMemory.
    const act_pool_capacity = 32;

    const PoolEntry = struct {
        buf: VkBuf = .{ .buf = null, .mem = null },
        size: usize = 0,
        in_use: bool = false,
        /// Released while a recorded dispatch may still read it; freed for
        /// reuse by `submitPending` once the command buffer has completed.
        release_on_submit: bool = false,
    };

    /// Get a pooled buffer of at least `size` bytes.
    /// Returns a buffer from the pool if available, otherwise creates a new one.
    fn getPooledBuf(self: *VulkanBackend, size: usize) VkBuf {
        // Try to find a free buffer with sufficient size
        var best_idx: ?usize = null;
        var best_size: usize = std.math.maxInt(usize);
        for (0..self.act_pool_count) |i| {
            if (!self.act_pool[i].in_use and self.act_pool[i].size >= size and self.act_pool[i].size < best_size) {
                best_idx = i;
                best_size = self.act_pool[i].size;
            }
        }
        if (best_idx) |idx| {
            self.act_pool[idx].in_use = true;
            return self.act_pool[idx].buf;
        }
        // Create new buffer and add to pool
        const buf = self.createBuffer(size);
        if (self.act_pool_count < act_pool_capacity) {
            self.act_pool[self.act_pool_count] = .{ .buf = buf, .size = size, .in_use = true };
            self.act_pool_count += 1;
        }
        return buf;
    }

    /// Return a buffer to the pool for reuse. While dispatches are recorded
    /// but not submitted, the buffer stays reserved until `submitPending`:
    /// pooled memory is host-mapped, so a later op's `uploadBuffer` into it
    /// would overwrite data the pending dispatch has not read yet.
    fn releasePooledBuf(self: *VulkanBackend, buf: VkBuf) void {
        for (0..self.act_pool_count) |i| {
            if (self.act_pool[i].buf.buf == buf.buf) {
                if (self.cmd_recording) {
                    self.act_pool[i].release_on_submit = true;
                } else {
                    self.act_pool[i].in_use = false;
                }
                return;
            }
        }
        // Not in pool (pool was full when created): destroy it, after any
        // pending dispatch that reads it has run.
        self.submitPending();
        self.destroyBuffer(buf);
    }

    const PipelineInfo = struct {
        pipeline: VkPipeline = null,
        layout: VkPipelineLayout = null,
        desc_layout: VkDescriptorSetLayout = null,
        desc_set: VkDescriptorSet = null,
    };

    /// Look up a function pointer from the dynamically loaded Vulkan library.
    fn lookup(self: *VulkanBackend, comptime T: type, name: [:0]const u8) ?T {
        return self.lib.lookup(T, name);
    }

    // ── Init ─────────────────────────────────────────────────────

    /// Errors from `init`.
    pub const InitError = std.mem.Allocator.Error || error{ VulkanNotAvailable, VulkanInitFailed, NoVulkanDevice, ShaderCompileFailed };

    /// Initialize the Vulkan backend: load library, create instance/device, compile SPIR-V pipelines.
    /// Caller owns the result and must call `deinit`. On error everything
    /// created so far is released.
    pub fn init(allocator: std.mem.Allocator, device_id: u32) InitError!VulkanBackend {
        var self = VulkanBackend{};
        self.allocator = allocator;
        self.budget_allocator = allocator;
        self.buf_cache = std.AutoHashMap(usize, CachedBuf).init(allocator);
        try self.buf_cache.ensureTotalCapacity(backend_mod.buf_cache_initial_capacity);
        self.act_cache = std.AutoHashMap(usize, ActBuf).init(allocator);
        errdefer self.act_cache.deinit();
        errdefer self.buf_cache.deinit();
        errdefer self.deinitCachedBuffers();

        self.lib = @import("../dynlib.zig").open(vk_lib_name) orelse return error.VulkanNotAvailable;
        errdefer self.lib.close();

        // Resolve all function pointers
        const vkCreateInstance = self.lookup(FnCreateInstance, "vkCreateInstance") orelse return error.VulkanNotAvailable;
        self.vkDestroyInstance = self.lookup(FnDestroyInstance, "vkDestroyInstance") orelse return error.VulkanNotAvailable;
        self.vkEnumeratePhysicalDevices = self.lookup(FnEnumeratePhysicalDevices, "vkEnumeratePhysicalDevices") orelse return error.VulkanNotAvailable;
        self.vkGetPhysicalDeviceQueueFamilyProperties = self.lookup(FnGetPhysicalDeviceQueueFamilyProperties, "vkGetPhysicalDeviceQueueFamilyProperties") orelse return error.VulkanNotAvailable;
        self.vkGetPhysicalDeviceMemoryProperties = self.lookup(FnGetPhysicalDeviceMemoryProperties, "vkGetPhysicalDeviceMemoryProperties") orelse return error.VulkanNotAvailable;
        self.vkCreateDevice = self.lookup(FnCreateDevice, "vkCreateDevice") orelse return error.VulkanNotAvailable;
        self.vkDestroyDevice = self.lookup(FnDestroyDevice, "vkDestroyDevice") orelse return error.VulkanNotAvailable;
        self.vkGetDeviceQueue = self.lookup(FnGetDeviceQueue, "vkGetDeviceQueue") orelse return error.VulkanNotAvailable;
        self.vkDeviceWaitIdle = self.lookup(FnDeviceWaitIdle, "vkDeviceWaitIdle") orelse return error.VulkanNotAvailable;
        self.vkCreateCommandPool = self.lookup(FnCreateCommandPool, "vkCreateCommandPool") orelse return error.VulkanNotAvailable;
        self.vkDestroyCommandPool = self.lookup(FnDestroyCommandPool, "vkDestroyCommandPool") orelse return error.VulkanNotAvailable;
        self.vkAllocateCommandBuffers = self.lookup(FnAllocateCommandBuffers, "vkAllocateCommandBuffers") orelse return error.VulkanNotAvailable;
        self.vkResetCommandBuffer = self.lookup(FnResetCommandBuffer, "vkResetCommandBuffer") orelse return error.VulkanNotAvailable;
        self.vkBeginCommandBuffer = self.lookup(FnBeginCommandBuffer, "vkBeginCommandBuffer") orelse return error.VulkanNotAvailable;
        self.vkEndCommandBuffer = self.lookup(FnEndCommandBuffer, "vkEndCommandBuffer") orelse return error.VulkanNotAvailable;
        self.vkCreateFence = self.lookup(FnCreateFence, "vkCreateFence") orelse return error.VulkanNotAvailable;
        self.vkDestroyFence = self.lookup(FnDestroyFence, "vkDestroyFence") orelse return error.VulkanNotAvailable;
        self.vkResetFences = self.lookup(FnResetFences, "vkResetFences") orelse return error.VulkanNotAvailable;
        self.vkWaitForFences = self.lookup(FnWaitForFences, "vkWaitForFences") orelse return error.VulkanNotAvailable;
        self.vkQueueSubmit = self.lookup(FnQueueSubmit, "vkQueueSubmit") orelse return error.VulkanNotAvailable;
        self.vkCreateDescriptorPool = self.lookup(FnCreateDescriptorPool, "vkCreateDescriptorPool") orelse return error.VulkanNotAvailable;
        self.vkDestroyDescriptorPool = self.lookup(FnDestroyDescriptorPool, "vkDestroyDescriptorPool") orelse return error.VulkanNotAvailable;
        self.vkAllocateDescriptorSets = self.lookup(FnAllocateDescriptorSets, "vkAllocateDescriptorSets") orelse return error.VulkanNotAvailable;
        self.vkFreeDescriptorSets = self.lookup(FnFreeDescriptorSets, "vkFreeDescriptorSets") orelse return error.VulkanNotAvailable;
        self.vkResetDescriptorPool = self.lookup(FnResetDescriptorPool, "vkResetDescriptorPool") orelse return error.VulkanNotAvailable;
        self.vkUpdateDescriptorSets = self.lookup(FnUpdateDescriptorSets, "vkUpdateDescriptorSets") orelse return error.VulkanNotAvailable;
        self.vkCreateDescriptorSetLayout = self.lookup(FnCreateDescriptorSetLayout, "vkCreateDescriptorSetLayout") orelse return error.VulkanNotAvailable;
        self.vkDestroyDescriptorSetLayout = self.lookup(FnDestroyDescriptorSetLayout, "vkDestroyDescriptorSetLayout") orelse return error.VulkanNotAvailable;
        self.vkCreatePipelineLayout = self.lookup(FnCreatePipelineLayout, "vkCreatePipelineLayout") orelse return error.VulkanNotAvailable;
        self.vkDestroyPipelineLayout = self.lookup(FnDestroyPipelineLayout, "vkDestroyPipelineLayout") orelse return error.VulkanNotAvailable;
        self.vkCreateComputePipelines = self.lookup(FnCreateComputePipelines, "vkCreateComputePipelines") orelse return error.VulkanNotAvailable;
        self.vkDestroyPipeline = self.lookup(FnDestroyPipeline, "vkDestroyPipeline") orelse return error.VulkanNotAvailable;
        self.vkCreatePipelineCache = self.lookup(FnCreatePipelineCache, "vkCreatePipelineCache");
        self.vkGetPipelineCacheData = self.lookup(FnGetPipelineCacheData, "vkGetPipelineCacheData");
        self.vkDestroyPipelineCache = self.lookup(FnDestroyPipelineCache, "vkDestroyPipelineCache");
        self.vkCreateShaderModule = self.lookup(FnCreateShaderModule, "vkCreateShaderModule") orelse return error.VulkanNotAvailable;
        self.vkDestroyShaderModule = self.lookup(FnDestroyShaderModule, "vkDestroyShaderModule") orelse return error.VulkanNotAvailable;
        self.vkCreateBuffer = self.lookup(FnCreateBuffer, "vkCreateBuffer") orelse return error.VulkanNotAvailable;
        self.vkDestroyBuffer = self.lookup(FnDestroyBuffer, "vkDestroyBuffer") orelse return error.VulkanNotAvailable;
        self.vkGetBufferMemoryRequirements = self.lookup(FnGetBufferMemoryRequirements, "vkGetBufferMemoryRequirements") orelse return error.VulkanNotAvailable;
        self.vkAllocateMemory = self.lookup(FnAllocateMemory, "vkAllocateMemory") orelse return error.VulkanNotAvailable;
        self.vkFreeMemory = self.lookup(FnFreeMemory, "vkFreeMemory") orelse return error.VulkanNotAvailable;
        self.vkBindBufferMemory = self.lookup(FnBindBufferMemory, "vkBindBufferMemory") orelse return error.VulkanNotAvailable;
        self.vkMapMemory = self.lookup(FnMapMemory, "vkMapMemory") orelse return error.VulkanNotAvailable;
        self.vkUnmapMemory = self.lookup(FnUnmapMemory, "vkUnmapMemory") orelse return error.VulkanNotAvailable;
        self.vkCmdBindPipeline = self.lookup(FnCmdBindPipeline, "vkCmdBindPipeline") orelse return error.VulkanNotAvailable;
        self.vkCmdBindDescriptorSets = self.lookup(FnCmdBindDescriptorSets, "vkCmdBindDescriptorSets") orelse return error.VulkanNotAvailable;
        self.vkCmdPushConstants = self.lookup(FnCmdPushConstants, "vkCmdPushConstants") orelse return error.VulkanNotAvailable;
        self.vkCmdDispatch = self.lookup(FnCmdDispatch, "vkCmdDispatch") orelse return error.VulkanNotAvailable;
        self.vkCmdPipelineBarrier = self.lookup(FnCmdPipelineBarrier, "vkCmdPipelineBarrier") orelse return error.VulkanNotAvailable;
        // Push descriptor resolved after device creation (see below)

        // Create instance
        const app_info = VkApplicationInfo{
            .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
            .pNext = null,
            .pApplicationName = "agave",
            .applicationVersion = 1,
            .pEngineName = "agave",
            .engineVersion = 1,
            .apiVersion = VK_API_VERSION_1_1,
        };
        const inst_info = VkInstanceCreateInfo{
            .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            .pNext = null,
            .flags = 0,
            .pApplicationInfo = &app_info,
            .enabledLayerCount = 0,
            .ppEnabledLayerNames = null,
            .enabledExtensionCount = 0,
            .ppEnabledExtensionNames = null,
        };
        const inst_result = vkCreateInstance(&inst_info, null, &self.instance);
        if (inst_result != VK_SUCCESS) {
            // A failed create leaves the handle undefined.
            self.instance = null;
            return error.VulkanInitFailed;
        }
        errdefer self.destroyDeviceObjects();

        // Pick first physical device
        var dev_count: u32 = 0;
        _ = self.vkEnumeratePhysicalDevices(self.instance, &dev_count, null);
        if (dev_count == 0) return error.NoVulkanDevice;
        // The fill call writes at most dev_count entries, so clamp it to the array.
        dev_count = @min(dev_count, max_physical_devices);
        if (device_id >= dev_count) return error.NoVulkanDevice;
        var devs: [max_physical_devices]VkPhysicalDevice = undefined;
        _ = self.vkEnumeratePhysicalDevices(self.instance, &dev_count, &devs);
        self.phys_device = devs[device_id];

        // Query device properties (name, API version)
        if (self.lookup(FnGetPhysicalDeviceProperties, "vkGetPhysicalDeviceProperties")) |getProps| {
            var props: VkPhysicalDeviceProperties = undefined;
            getProps(self.phys_device, &props);
            self.api_version = props.apiVersion;
            const name_len = std.mem.findScalar(u8, &props.deviceName, 0) orelse props.deviceName.len;
            @memcpy(self.device_name[0..name_len], props.deviceName[0..name_len]);
            self.device_name_len = name_len;
            // Format "Vulkan X.Y / driver 0x..." from VK_API_VERSION plus
            // VkPhysicalDeviceProperties.driverVersion. The API version is
            // identical across driver updates; benchmark baselines key on
            // this string, so it must name the driver, not only the API.
            const vk_major = (props.apiVersion >> 22) & 0x7F;
            const vk_minor = (props.apiVersion >> 12) & 0x3FF;
            _ = std.mem.print(&self.vk_ver_str, "Vulkan {d}.{d} driver {x}", .{ vk_major, vk_minor, props.driverVersion }) catch {
                @memcpy(self.vk_ver_str[0..6], "Vulkan");
            };
        }

        // Query total device-local VRAM
        {
            var mem_props: VkPhysicalDeviceMemoryProperties = undefined;
            self.vkGetPhysicalDeviceMemoryProperties(self.phys_device, &mem_props);
            var total: usize = 0;
            for (0..mem_props.memoryHeapCount) |i| {
                if (mem_props.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT != 0) {
                    total += mem_props.memoryHeaps[i].size;
                }
            }
            self.total_vram = total;
        }

        // Find compute queue family
        var qf_count: u32 = 0;
        self.vkGetPhysicalDeviceQueueFamilyProperties(self.phys_device, &qf_count, null);
        qf_count = @min(qf_count, max_queue_families);
        var qf_props: [max_queue_families]VkQueueFamilyProperties = undefined;
        self.vkGetPhysicalDeviceQueueFamilyProperties(self.phys_device, &qf_count, &qf_props);
        for (0..qf_count) |i| {
            if (qf_props[i].queueFlags & VK_QUEUE_COMPUTE_BIT != 0) {
                self.queue_family = @intCast(i);
                break;
            }
        }

        // Create logical device
        const queue_priority: f32 = 1.0;
        const queue_ci = VkDeviceQueueCreateInfo{
            .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            .pNext = null,
            .flags = 0,
            .queueFamilyIndex = self.queue_family,
            .queueCount = 1,
            .pQueuePriorities = &queue_priority,
        };
        const dev_ci = VkDeviceCreateInfo{
            .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            .pNext = null,
            .flags = 0,
            .queueCreateInfoCount = 1,
            .pQueueCreateInfos = &queue_ci,
            .enabledLayerCount = 0,
            .ppEnabledLayerNames = null,
            .enabledExtensionCount = 1,
            .ppEnabledExtensionNames = &[_][*:0]const u8{"VK_KHR_push_descriptor"},
            .pEnabledFeatures = null,
        };
        if (self.vkCreateDevice(self.phys_device, &dev_ci, null, &self.device) != VK_SUCCESS) {
            // Retry without push descriptor (not all drivers support it)
            const dev_ci_fallback = VkDeviceCreateInfo{
                .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
                .pNext = null,
                .flags = 0,
                .queueCreateInfoCount = 1,
                .pQueueCreateInfos = &queue_ci,
                .enabledLayerCount = 0,
                .ppEnabledLayerNames = null,
                .enabledExtensionCount = 0,
                .ppEnabledExtensionNames = null,
                .pEnabledFeatures = null,
            };
            if (self.vkCreateDevice(self.phys_device, &dev_ci_fallback, null, &self.device) != VK_SUCCESS) {
                self.device = null;
                return error.VulkanInitFailed;
            }
        }

        self.vkGetDeviceQueue(self.device, self.queue_family, 0, &self.queue);

        // Push descriptor stays disabled: RADV crashes during command buffer execution.
        // Descriptor set layout flag and function are correct but GPU segfaults.
        // Needs RenderDoc / RADV debug build for further investigation.

        // Command pool + buffer
        const pool_ci = VkCommandPoolCreateInfo{
            .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            .pNext = null,
            .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            .queueFamilyIndex = self.queue_family,
        };
        if (self.vkCreateCommandPool(self.device, &pool_ci, null, &self.cmd_pool) != VK_SUCCESS) {
            self.cmd_pool = null;
            return error.VulkanInitFailed;
        }

        const alloc_ci = VkCommandBufferAllocateInfo{
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .pNext = null,
            .commandPool = self.cmd_pool,
            .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            .commandBufferCount = 1,
        };
        if (self.vkAllocateCommandBuffers(self.device, &alloc_ci, &self.cmd_buf) != VK_SUCCESS)
            return error.VulkanInitFailed;

        // Fence
        const fence_ci = VkFenceCreateInfo{
            .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
            .pNext = null,
            .flags = 0,
        };
        if (self.vkCreateFence(self.device, &fence_ci, null, &self.fence) != VK_SUCCESS) {
            self.fence = null;
            return error.VulkanInitFailed;
        }

        // Descriptor pool (increased for more shader pipelines)
        const pool_sizes = [_]VkDescriptorPoolSize{
            .{ .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = max_descriptors },
        };
        const dp_ci = VkDescriptorPoolCreateInfo{
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            .pNext = null,
            .flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
            .maxSets = max_descriptor_sets,
            .poolSizeCount = 1,
            .pPoolSizes = &pool_sizes,
        };
        if (self.vkCreateDescriptorPool(self.device, &dp_ci, null, &self.desc_pool) != VK_SUCCESS) {
            self.desc_pool = null;
            return error.VulkanInitFailed;
        }

        // Find best memory type: prefer DEVICE_LOCAL + HOST_VISIBLE + HOST_COHERENT (ReBAR/SAM)
        // for VRAM-speed access with direct mapping. Fall back to HOST_VISIBLE + HOST_COHERENT.
        var mem_props: VkPhysicalDeviceMemoryProperties = undefined;
        self.vkGetPhysicalDeviceMemoryProperties(self.phys_device, &mem_props);
        const wanted = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        const ideal = wanted | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        var found_fallback: bool = false;
        for (0..mem_props.memoryTypeCount) |i| {
            const flags = mem_props.memoryTypes[i].propertyFlags;
            if (flags & ideal == ideal) {
                self.host_mem_type = @intCast(i);
                break;
            }
            if (!found_fallback and flags & wanted == wanted) {
                self.host_mem_type = @intCast(i);
                found_fallback = true;
            }
        }

        // Pipeline cache: load from disk if available (speeds up re-init on software renderers).
        // macOS KosmicKrisp crashes on replay, so persist_pipeline_cache is false there.
        if (self.vkCreatePipelineCache) |createCache| {
            const initial_data = if (persist_pipeline_cache) loadVkCacheFile(allocator) else null;
            defer if (initial_data) |d| allocator.free(d);
            const ci = VkPipelineCacheCreateInfo{
                .initialDataSize = if (initial_data) |d| d.len else 0,
                .pInitialData = if (initial_data) |d| d.ptr else null,
            };
            if (createCache(self.device, &ci, null, &self.pipeline_cache) != VK_SUCCESS) self.pipeline_cache = null;
            if (initial_data != null) std.log.info("Vulkan: loaded pipeline cache", .{});
        }

        // Create pipelines, bindings, push_size
        // Elementwise: 2 bufs (in, out), 4 bytes push (n)
        self.pipe_silu = try self.createPipeline(spv_silu, 2, 4);
        self.pipe_gelu = try self.createPipeline(spv_gelu, 2, 4);
        // Binary: 3 bufs (a, b, out), 4 bytes push (n)
        self.pipe_add = try self.createPipeline(spv_add, 3, 4);
        self.pipe_mul = try self.createPipeline(spv_mul, 3, 4);
        // Fused activation*mul: 3 bufs (a, b, out), 4 bytes push (n)
        self.pipe_silu_mul = try self.createPipeline(spv_silu_mul, 3, 4);
        self.pipe_gelu_mul = try self.createPipeline(spv_gelu_mul, 3, 4);
        // Sigmoid*mul: 2 bufs (data in-place, gate), 4 bytes push (n)
        self.pipe_sigmoid_mul = try self.createPipeline(spv_sigmoid_mul, 2, 4);
        // Deinterleave: 3 bufs (in, out_a, out_b), 8 bytes push (stride, n_pairs)
        self.pipe_deinterleave = try self.createPipeline(spv_deinterleave, 3, 8);
        // Split Q+gate: 3 bufs (qg, q_out, g_out), 8 bytes push (hd, nh)
        self.pipe_split_qgate = try self.createPipeline(spv_split_qgate, 3, 8);
        // Add scaled: 2 bufs (src, dst in-place), 8 bytes push (n, scale)
        self.pipe_add_scaled = try self.createPipeline(spv_add_scaled, 2, 8);
        // Fused add+rmsNorm: 4 bufs (data in-place, residual, weight, out), 8 bytes push (n, eps)
        self.pipe_add_rms_norm = try self.createPipeline(spv_add_rms_norm, 4, 8);
        // Fused rmsNorm+accumulate: 3 bufs (a read-only, weight, b in-place), 8 bytes push (n, eps)
        self.pipe_rms_norm_add = try self.createPipeline(spv_rms_norm_add, 3, 8);
        // Normalization: rmsNorm 3 bufs, 8 bytes push (n, eps)
        self.pipe_rms_norm = try self.createPipeline(spv_rms_norm, 3, 8);
        // Per-head rmsNorm: 2 bufs (data in-place, weight), 12 bytes push (n_heads, head_dim, eps)
        self.pipe_rms_norm_multi = try self.createPipeline(spv_rms_norm_multi, 2, 12);
        // Softmax: 1 buf (in-place), 4 bytes push (n)
        self.pipe_softmax = try self.createPipeline(spv_softmax, 1, 4);
        // L2 norm: 1 buf (in-place), 8 bytes push (n, eps)
        self.pipe_l2_norm = try self.createPipeline(spv_l2_norm, 1, 8);
        // RoPE: 1 buf (in-place), 20 bytes push (pos, n_heads, head_dim, rope_dim, theta)
        self.pipe_rope = try self.createPipeline(spv_rope, 1, 20);
        // GEMV: 3 bufs (x, W, y), 8 bytes push (n, k)
        self.pipe_gemv_f32 = try self.createPipeline(spv_gemv_f32, 3, 8);
        self.pipe_gemv_q8_0 = try self.createPipeline(spv_gemv_q8_0, 3, 8);
        self.pipe_gemv_q4_0 = try self.createPipeline(spv_gemv_q4_0, 3, 8);
        self.pipe_gemv_q4_1 = try self.createPipeline(spv_gemv_q4_1, 3, 8);
        self.pipe_gemv_q5_0 = try self.createPipeline(spv_gemv_q5_0, 3, 8);
        self.pipe_gemv_q2_k = try self.createPipeline(spv_gemv_q2_k, 3, 8);
        self.pipe_gemv_q3_k = try self.createPipeline(spv_gemv_q3_k, 3, 8);
        self.pipe_gemv_iq4_nl = try self.createPipeline(spv_gemv_iq4_nl, 3, 8);
        self.pipe_gemv_iq4_xs = try self.createPipeline(spv_gemv_iq4_xs, 3, 8);
        self.pipe_gemv_bf16 = try self.createPipeline(spv_gemv_bf16, 3, 8);
        self.pipe_gemv_f16 = try self.createPipeline(spv_gemv_f16, 3, 8);
        self.pipe_gemv_q4_k = try self.createPipeline(spv_gemv_q4_k, 3, 8);
        self.pipe_gemv_q5_k = try self.createPipeline(spv_gemv_q5_k, 3, 8);
        self.pipe_gemv_q6_k = try self.createPipeline(spv_gemv_q6_k, 3, 8);
        self.pipe_gemv_fp8_e4m3 = try self.createPipeline(spv_gemv_fp8_e4m3, 3, 8);
        self.pipe_gemv_fp8_e5m2 = try self.createPipeline(spv_gemv_fp8_e5m2, 3, 8);
        self.pipe_gemv_t_q8_0 = try self.createPipeline(spv_gemv_t_q8_0, 3, 8);
        // NVFP4: 4 bufs (x, w_packed, scale, y), 8 bytes push (n, k)
        self.pipe_gemv_nvfp4_st = try self.createPipeline(spv_gemv_nvfp4_st, 4, 8);
        // MLX Q4: 5 bufs (x, w, scale, bias, y), 8 bytes push (n, k)
        self.pipe_gemv_mlx_q4 = try self.createPipeline(spv_gemv_mlx_q4, 5, 8);
        // MXFP4: 4 bufs (x, w_packed, scale, y), 16 bytes push (n, k, gs, scale_fmt)
        self.pipe_gemv_mxfp4_st = try self.createPipeline(spv_gemv_mxfp4_st, 4, mxfp4_push_bytes);
        // GPTQ: 5 bufs (x, qweight, scales, qzeros, y), 12 bytes push (n, k, group_size)
        self.pipe_gemv_gptq = try self.createPipeline(spv_gemv_gptq, 5, 12);
        // AWQ: 5 bufs (x, qweight, scales, qzeros, y), 12 bytes push (n, k, group_size)
        self.pipe_gemv_awq = try self.createPipeline(spv_gemv_awq, 5, 12);
        // HQQ: 5 bufs (x, w_q, scale, zero, y), 12 bytes push (n, k, group_size)
        self.pipe_gemv_hqq = try self.createPipeline(spv_gemv_hqq, 5, 12);
        // TQ1_0: 3 bufs (x, w, y), 8 bytes push (n, k)
        self.pipe_gemv_tq1_0 = try self.createPipeline(spv_gemv_tq1_0, 3, 8);
        // TQ2_0: 3 bufs (x, w, y), 8 bytes push (n, k)
        self.pipe_gemv_tq2_0 = try self.createPipeline(spv_gemv_tq2_0, 3, 8);
        // SDPA: 4 bufs (Q, K, V, out), 20 bytes push (nh, nkv, hd, sl, scale)
        self.pipe_sdpa = try self.createPipeline(spv_sdpa, 4, 20);
        // SDPA TurboQuant: 4 bufs (Q, K_raw, V_raw, out), 36 bytes push
        // (nh, nkv, hd, sl, scale, bits_k, bits_v, block_bytes_k, block_bytes_v)
        // ponytail: optional, subgroup ops missing on some drivers (e.g. KosmicKrisp)
        self.pipe_sdpa_turbo = self.createPipeline(spv_sdpa_turbo, 4, 36) catch blk: {
            std.log.warn("Vulkan: sdpa_turbo unavailable (no subgroup support), TurboQuant KV disabled", .{});
            break :blk .{};
        };
        // SDPA paged: 5 bufs (Q, K_flat, V_flat, out, block_table), 24 bytes push
        // (nh, nkv, hd, sl, scale, paged_bs)
        self.pipe_sdpa_paged = try self.createPipeline(spv_sdpa_paged, 5, 24);
        // Embedding: 3 bufs (token_id, emb_table, output), 8 bytes push (vocab_size, n_embd)
        self.pipe_embedding = try self.createPipeline(spv_embedding, 3, 12);
        // Conv1d: 4 bufs (input, state, conv_w, output), 8 bytes push (conv_ch, d_conv)
        self.pipe_conv1d = try self.createPipeline(spv_conv1d, 5, 12);
        // DeltaNet recurrence: 9 bufs, 32 bytes push (8 x u32/f32)
        self.pipe_deltanet = try self.createPipeline(spv_deltanet, 9, 32);
        // sdpaTree: 7 bufs, 24 bytes push (nh, nkv, hd, prefix_len, n_nodes, scale)
        self.pipe_sdpa_tree = try self.createPipeline(spv_sdpa_tree, 7, 24);

        // Save pipeline cache to disk for faster re-init next time.
        if (persist_pipeline_cache and self.pipeline_cache != null) {
            if (self.vkGetPipelineCacheData) |getData| {
                var data_size: usize = 0;
                _ = getData(self.device, self.pipeline_cache, &data_size, null);
                if (data_size > 0) {
                    if (allocator.alloc(u8, data_size) catch null) |d| {
                        defer allocator.free(d);
                        // Only save if the second call succeeds (VK_SUCCESS=0).
                        if (getData(self.device, self.pipeline_cache, &data_size, d.ptr) == 0) {
                            saveVkCacheFile(d[0..data_size]);
                        }
                    }
                }
            }
        }

        return self;
    }

    /// Release all cached GPU buffers (used by deinit and errdefer).
    fn deinitCachedBuffers(self: *VulkanBackend) void {
        var it = self.buf_cache.valueIterator();
        while (it.next()) |cached| {
            self.vkDestroyBuffer(self.device, cached.vk_buf.buf, null);
            self.vkFreeMemory(self.device, cached.vk_buf.mem, null);
        }
        self.buf_cache.clearRetainingCapacity();
    }

    /// Resolve `addr[0..size]` inside an already-cached activation buffer.
    ///
    /// This is what lets a batched op's per-token `ptr + t * stride` share the
    /// parent allocation instead of uploading its own copy from host memory,
    /// which would miss whatever the GPU has written to the parent and not yet
    /// flushed. Returns null when the range is not contained, or when its byte
    /// offset is not descriptor-aligned; the caller then falls back to a private
    /// buffer, which is correct, just slower.
    fn findContainingAct(self: *VulkanBackend, addr: usize, size: usize, comptime mark_dirty: bool, comptime refresh_stale: bool) ?VkBuf {
        var it = self.act_cache.iterator();
        while (it.next()) |entry| {
            const base = entry.key_ptr.*;
            const act = entry.value_ptr;
            if (addr < base or addr + size > base + act.size) continue;
            const off = addr - base;
            if (off % storage_buffer_offset_align != 0) return null;
            if (refresh_stale and act.state == .stale) {
                // Refresh the WHOLE parent: `stale` describes all of it, and a
                // sibling sub-range will read the rest.
                self.uploadBuffer(act.vk_buf.mem, @as([*]const u8, @ptrFromInt(base)), act.size);
                act.state = .clean;
            }
            if (mark_dirty) act.state = .dirty;
            return .{ .buf = act.vk_buf.buf, .mem = act.vk_buf.mem, .offset = act.vk_buf.offset + off };
        }
        return null;
    }

    /// Get GPU buffer for a read-only input. Re-uploads from host if stale.
    fn getInputBuf(self: *VulkanBackend, ptr: anytype, size: usize) VkBuf {
        const addr = @intFromPtr(ptr);
        if (self.act_cache.getPtr(addr)) |act| {
            if (act.size >= size) {
                if (act.state == .stale) {
                    // Upload act.size, not size: `stale` marks the WHOLE buffer, and
                    // a caller asking for a prefix (a batched op's first token) would
                    // otherwise refresh only that prefix and then mark everything
                    // clean, leaving tokens 1..n-1 reading stale device bytes. Correct
                    // at n_tok == 1, silently wrong above it.
                    self.uploadBuffer(act.vk_buf.mem, @ptrCast(ptr), act.size);
                    act.state = .clean;
                }
                return act.vk_buf;
            }
            self.destroyBuffer(act.vk_buf);
            _ = self.act_cache.remove(addr);
        }
        if (self.findContainingAct(addr, size, false, true)) |sub| return sub;
        if (self.buf_cache.get(addr)) |cached| {
            if (cached.size >= size) return cached.vk_buf;
        }
        const buf = self.createBuffer(size);
        self.uploadBuffer(buf.mem, @ptrCast(ptr), size);
        self.act_cache.put(addr, .{ .vk_buf = buf, .size = size, .state = .clean }) catch |err| {
            std.log.warn("Vulkan activation cache insert failed: {}; buffer freed", .{err});
            self.destroyBuffer(buf);
            const retry = self.createBuffer(size);
            self.uploadBuffer(retry.mem, @ptrCast(ptr), size);
            return retry;
        };
        return buf;
    }

    /// Get GPU buffer for a write-only output. Reuses existing allocation.
    fn getOutputBuf(self: *VulkanBackend, ptr: anytype, size: usize) VkBuf {
        const addr = @intFromPtr(ptr);
        if (self.act_cache.getPtr(addr)) |act| {
            if (act.size >= size) {
                act.state = .dirty;
                return act.vk_buf;
            }
            self.destroyBuffer(act.vk_buf);
            _ = self.act_cache.remove(addr);
        }
        if (self.findContainingAct(addr, size, true, false)) |sub| return sub;
        const buf = self.createBuffer(size);
        self.act_cache.put(addr, .{ .vk_buf = buf, .size = size, .state = .dirty }) catch |err| {
            std.log.warn("Vulkan activation cache insert failed: {}; buffer freed", .{err});
            self.destroyBuffer(buf);
            return self.createBuffer(size);
        };
        return buf;
    }

    /// Get GPU buffer for in-place read+write. Re-uploads if stale, marks dirty.
    fn getInPlaceBuf(self: *VulkanBackend, ptr: anytype, size: usize) VkBuf {
        const addr = @intFromPtr(ptr);
        if (self.act_cache.getPtr(addr)) |act| {
            if (act.size >= size) {
                if (act.state == .stale) {
                    // act.size, not size: `stale` describes the whole buffer, so
                    // refreshing only a prefix leaves the rest stale on device.
                    self.uploadBuffer(act.vk_buf.mem, @ptrCast(ptr), act.size);
                }
                act.state = .dirty;
                return act.vk_buf;
            }
            self.destroyBuffer(act.vk_buf);
            _ = self.act_cache.remove(addr);
        }
        if (self.findContainingAct(addr, size, true, true)) |sub| return sub;
        const buf = self.createBuffer(size);
        self.uploadBuffer(buf.mem, @ptrCast(ptr), size);
        self.act_cache.put(addr, .{ .vk_buf = buf, .size = size, .state = .dirty }) catch |err| {
            std.log.warn("Vulkan activation cache insert failed: {}; buffer freed", .{err});
            self.destroyBuffer(buf);
            const retry = self.createBuffer(size);
            self.uploadBuffer(retry.mem, @ptrCast(ptr), size);
            return retry;
        };
        return buf;
    }

    /// Download all dirty GPU buffers to host, mark everything stale.
    pub fn flushActivations(self: *VulkanBackend) void {
        self.submitPending();
        var it = self.act_cache.iterator();
        while (it.next()) |entry| {
            if (entry.value_ptr.state == .dirty) {
                const host_ptr: [*]u8 = @ptrFromInt(entry.key_ptr.*);
                self.downloadBuf(entry.value_ptr.vk_buf.mem, host_ptr, entry.value_ptr.size);
            }
            entry.value_ptr.state = .stale;
        }
    }

    /// Mark activation buffer as stale so next GPU access re-uploads from host.
    pub fn invalidateAct(self: *VulkanBackend, ptr: anytype) void {
        const addr = @intFromPtr(ptr);
        if (self.act_cache.getPtr(addr)) |act| {
            act.state = .stale;
        }
    }

    /// Host byte range an op reads or writes outside `act_cache`.
    const HostRange = struct {
        addr: usize,
        len: usize,

        fn of(ptr: anytype, len: usize) HostRange {
            return .{ .addr = @intFromPtr(ptr), .len = len };
        }

        fn overlaps(r: HostRange, base: usize, len: usize) bool {
            return r.addr < base + len and base < r.addr + r.len;
        }
    };

    /// Keep `act_cache` coherent for an op that uploads host `inputs` into
    /// pooled buffers and downloads into host `outputs`. If any entry over
    /// those ranges is dirty, the host copy is older than the GPU's, so flush
    /// first (which also leaves every entry stale). Otherwise mark entries
    /// over `outputs` stale: the op's host write makes their device copy old.
    fn syncHostRanges(self: *VulkanBackend, inputs: []const HostRange, outputs: []const HostRange) void {
        var it = self.act_cache.iterator();
        while (it.next()) |entry| {
            if (entry.value_ptr.state != .dirty) continue;
            const base = entry.key_ptr.*;
            for ([_][]const HostRange{ inputs, outputs }) |ranges| {
                for (ranges) |r| {
                    if (r.overlaps(base, entry.value_ptr.size)) {
                        self.flushActivations();
                        return;
                    }
                }
            }
        }
        it = self.act_cache.iterator();
        while (it.next()) |entry| {
            for (outputs) |r| {
                if (r.overlaps(entry.key_ptr.*, entry.value_ptr.size)) entry.value_ptr.state = .stale;
            }
        }
    }

    /// Evict a weight buffer from the cache so next access re-uploads.
    pub fn invalidateWeight(self: *VulkanBackend, ptr: anytype) void {
        const addr = @intFromPtr(ptr);
        if (self.buf_cache.getPtr(addr)) |cached| {
            self.destroyBuffer(cached.vk_buf);
            _ = self.buf_cache.remove(addr);
            if (self.weight_budget) |*wb| _ = wb.remove(addr);
        }
    }

    fn downloadBuf(self: *VulkanBackend, mem: VkDeviceMemory, data: [*]u8, size: usize) void {
        var mapped: ?*anyopaque = null;
        if (!vkCheck(self.vkMapMemory(self.device, mem, 0, size, 0, &mapped), "vkMapMemory(download)"))
            @panic("vkMapMemory failed");
        const ptr = mapped orelse @panic("vkMapMemory returned null");
        @memcpy(data[0..size], @as([*]const u8, @ptrCast(ptr))[0..size]);
        self.vkUnmapMemory(self.device, mem);
    }

    /// Release all Vulkan resources: cached buffers, pipelines, descriptor pool, device, and instance.
    pub fn deinit(self: *VulkanBackend) void {
        if (self.device == null) return;
        _ = self.vkDeviceWaitIdle(self.device);
        if (self.sdpa_flat_keys) |buf| self.allocator.free(buf);
        if (self.sdpa_flat_vals) |buf| self.allocator.free(buf);

        // Release pooled activation buffers
        for (0..self.act_pool_count) |i| {
            self.destroyBuffer(self.act_pool[i].buf);
        }

        // Release activation cache
        var act_it = self.act_cache.valueIterator();
        while (act_it.next()) |act| self.destroyBuffer(act.vk_buf);
        self.act_cache.deinit();

        // Release all cached weight buffers
        self.deinitCachedBuffers();
        self.buf_cache.deinit();
        if (self.weight_budget) |*wb| wb.deinit(self.budget_allocator);
        if (self.buffer_pool) |*bp| {
            var drain_buf: [backend_mod.buffer_pool_capacity]VkBuf = undefined;
            for (bp.drain(&drain_buf)) |b| {
                self.vkDestroyBuffer(self.device, b.buf, null);
                self.vkFreeMemory(self.device, b.mem, null);
            }
            bp.deinit(self.budget_allocator);
        }

        self.destroyDeviceObjects();
        self.lib.close();
    }

    /// Destroy pipelines, pools, the fence, the pipeline cache, the device
    /// and the instance, skipping any not created yet. Shared by deinit and
    /// the init error path.
    fn destroyDeviceObjects(self: *VulkanBackend) void {
        if (self.device != null) {
            inline for (@typeInfo(VulkanBackend).@"struct".field_names, @typeInfo(VulkanBackend).@"struct".field_types) |name, T| {
                if (comptime T == PipelineInfo and std.mem.startsWith(u8, name, "pipe_")) {
                    const p = &@field(self, name);
                    if (p.pipeline != null) self.vkDestroyPipeline(self.device, p.pipeline, null);
                    if (p.layout != null) self.vkDestroyPipelineLayout(self.device, p.layout, null);
                    if (p.desc_layout != null) self.vkDestroyDescriptorSetLayout(self.device, p.desc_layout, null);
                    p.* = .{};
                }
            }
            if (self.desc_pool != null) self.vkDestroyDescriptorPool(self.device, self.desc_pool, null);
            if (self.fence != null) self.vkDestroyFence(self.device, self.fence, null);
            if (self.cmd_pool != null) self.vkDestroyCommandPool(self.device, self.cmd_pool, null);
            if (self.pipeline_cache != null) {
                if (self.vkDestroyPipelineCache) |destroyCache| destroyCache(self.device, self.pipeline_cache, null);
            }
            self.vkDestroyDevice(self.device, null);
            self.device = null;
        }
        if (self.instance != null) self.vkDestroyInstance(self.instance, null);
        self.instance = null;
    }

    fn createPipeline(self: *VulkanBackend, spv: []const u8, n_bindings: u32, push_size: u32) (std.mem.Allocator.Error || error{ ShaderCompileFailed, VulkanInitFailed })!PipelineInfo {
        // @embedFile blobs are 1-byte aligned but pCode needs `*const u32`
        // (align 4): copy into an aligned buffer before handing to Vulkan.
        const aligned_code = try self.allocator.alignedAlloc(u8, .@"4", spv.len);
        defer self.allocator.free(aligned_code);
        @memcpy(aligned_code, spv);
        // Shader module
        const mod_ci = VkShaderModuleCreateInfo{
            .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            .pNext = null,
            .flags = 0,
            .codeSize = spv.len,
            .pCode = @ptrCast(@alignCast(aligned_code.ptr)),
        };
        var shader_mod: VkShaderModule = null;
        if (self.vkCreateShaderModule(self.device, &mod_ci, null, &shader_mod) != VK_SUCCESS)
            return error.ShaderCompileFailed;
        errdefer self.vkDestroyShaderModule(self.device, shader_mod, null);

        // Descriptor set layout
        var bindings: [16]VkDescriptorSetLayoutBinding = undefined;
        for (0..n_bindings) |i| {
            bindings[i] = .{
                .binding = @intCast(i),
                .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                .descriptorCount = 1,
                .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
                .pImmutableSamplers = null,
            };
        }
        const push_desc_flag: VkFlags = if (self.vkCmdPushDescriptorSet != null) 0x1 else 0; // VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR
        const dsl_ci = VkDescriptorSetLayoutCreateInfo{
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .pNext = null,
            .flags = push_desc_flag,
            .bindingCount = n_bindings,
            .pBindings = @ptrCast(&bindings),
        };
        var desc_layout: VkDescriptorSetLayout = null;
        if (self.vkCreateDescriptorSetLayout(self.device, &dsl_ci, null, &desc_layout) != VK_SUCCESS)
            return error.VulkanInitFailed;
        errdefer self.vkDestroyDescriptorSetLayout(self.device, desc_layout, null);

        // Pipeline layout with push constants
        const push_range = VkPushConstantRange{
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
            .offset = 0,
            .size = push_size,
        };
        const pl_ci = VkPipelineLayoutCreateInfo{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .pNext = null,
            .flags = 0,
            .setLayoutCount = 1,
            .pSetLayouts = &desc_layout,
            .pushConstantRangeCount = 1,
            .pPushConstantRanges = &push_range,
        };
        var pipe_layout: VkPipelineLayout = null;
        if (self.vkCreatePipelineLayout(self.device, &pl_ci, null, &pipe_layout) != VK_SUCCESS)
            return error.VulkanInitFailed;
        errdefer self.vkDestroyPipelineLayout(self.device, pipe_layout, null);

        // Compute pipeline
        const stage = VkPipelineShaderStageCreateInfo{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .pNext = null,
            .flags = 0,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = shader_mod,
            .pName = "main",
            .pSpecializationInfo = null,
        };
        const pipe_ci = VkComputePipelineCreateInfo{
            .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .pNext = null,
            .flags = 0,
            .stage = stage,
            .layout = pipe_layout,
            .basePipelineHandle = null,
            .basePipelineIndex = 0,
        };
        var pipeline: VkPipeline = null;
        if (self.vkCreateComputePipelines(self.device, self.pipeline_cache, 1, &pipe_ci, null, &pipeline) != VK_SUCCESS)
            return error.VulkanInitFailed;

        self.vkDestroyShaderModule(self.device, shader_mod, null);

        return .{
            .pipeline = pipeline,
            .layout = pipe_layout,
            .desc_layout = desc_layout,
        };
    }

    // ── Buffer helpers ───────────────────────────────────────────

    /// A storage buffer, optionally a sub-range of one.
    ///
    /// `offset` lets a batched op bind token `t`'s slice of a parent allocation
    /// instead of uploading its own copy. Shaders index from 0, so the descriptor
    /// carries the offset and the shader is unchanged. Only the owning entry
    /// (offset 0) may be destroyed or memory-mapped; a sub-range view borrows.
    const VkBuf = struct { buf: VkBuffer, mem: VkDeviceMemory, offset: usize = 0 };

    /// Vulkan's required limits cap `minStorageBufferOffsetAlignment` at 256, so a
    /// 256-aligned descriptor offset is legal on every implementation without
    /// querying the device. A sub-range that is not 256-aligned falls back to its
    /// own buffer rather than risking a validation error.
    const storage_buffer_offset_align: usize = 256;

    fn createBuffer(self: *VulkanBackend, size: usize) VkBuf {
        const buf_ci = VkBufferCreateInfo{
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .pNext = null,
            .flags = 0,
            .size = @max(size, 4),
            .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .queueFamilyIndexCount = 0,
            .pQueueFamilyIndices = null,
        };
        var buf: VkBuffer = null;
        if (!vkCheck(self.vkCreateBuffer(self.device, &buf_ci, null, &buf), "vkCreateBuffer"))
            @panic("vkCreateBuffer failed");

        var mem_req: VkMemoryRequirements = undefined;
        self.vkGetBufferMemoryRequirements(self.device, buf, &mem_req);

        const alloc_info = VkMemoryAllocateInfo{
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .pNext = null,
            .allocationSize = mem_req.size,
            .memoryTypeIndex = self.host_mem_type,
        };
        var mem: VkDeviceMemory = null;
        if (!vkCheck(self.vkAllocateMemory(self.device, &alloc_info, null, &mem), "vkAllocateMemory"))
            @panic("vkAllocateMemory failed, out of device memory");
        if (!vkCheck(self.vkBindBufferMemory(self.device, buf, mem, 0), "vkBindBufferMemory"))
            @panic("vkBindBufferMemory failed");

        return .{ .buf = buf, .mem = mem };
    }

    fn destroyBuffer(self: *VulkanBackend, b: VkBuf) void {
        // Flush pending commands before destroying, a buffer recorded in the command
        // buffer becomes invalid once destroyed, corrupting the command buffer state.
        if (self.cmd_recording) self.submitPending();
        self.vkDestroyBuffer(self.device, b.buf, null);
        self.vkFreeMemory(self.device, b.mem, null);
    }

    /// Get or create a GPU buffer for the given host pointer.
    /// If the pointer was seen before (e.g. mmap'd weights), returns the
    /// cached buffer without re-uploading. Otherwise creates a new buffer,
    /// uploads the data, and caches it for future calls.
    fn getOrUpload(self: *VulkanBackend, ptr: [*]const u8, size: usize) VkBuf {
        const addr = @intFromPtr(ptr);
        if (self.buf_cache.get(addr)) |cached| {
            if (cached.size >= size) {
                if (self.weight_budget) |*wb| _ = wb.touch(addr);
                return cached.vk_buf;
            }
            self.dropWeight(addr, cached.vk_buf);
        }
        if (self.weight_budget) |*wb| {
            const adm = wb.admit(addr, size, &self.evict_scratch);
            for (adm.evicted) |victim| {
                if (self.buf_cache.get(victim)) |c| self.dropWeight(victim, c.vk_buf);
            }
        }
        const buf = self.acquireWeightBuffer(size);
        self.uploadBuffer(buf.mem, ptr, size);
        self.buf_cache.put(addr, .{ .vk_buf = buf, .size = size }) catch |err| {
            std.log.warn("Vulkan buf_cache put failed: {}; buffer freed, budget entry dropped", .{err});
            self.releaseWeightBuffer(buf, size);
            if (self.weight_budget) |*wb| _ = wb.remove(addr);
            const retry = self.acquireWeightBuffer(size);
            self.uploadBuffer(retry.mem, ptr, size);
            return retry;
        };
        return buf;
    }

    /// Take a weight buffer of `size`, reusing a recycled one when the pool has
    /// it. Creating and destroying a VkBuffer per eviction costs far more than
    /// the transfer it brackets (see buffer_pool.zig), and a transformer frees a
    /// buffer of exactly the size the next layer's same-role weight needs.
    fn acquireWeightBuffer(self: *VulkanBackend, size: usize) VkBuf {
        if (self.buffer_pool) |*bp| {
            if (bp.acquire(size)) |buf| return buf;
        }
        return self.createBuffer(size);
    }

    /// Free one cached weight's buffer and drop every record of it. The buffer
    /// goes to the pool when one is active; `destroyBuffer` submits pending
    /// commands first, so the fallback is safe mid-recording.
    fn dropWeight(self: *VulkanBackend, addr: usize, buf: VkBuf) void {
        self.releaseWeightBuffer(buf, if (self.buf_cache.get(addr)) |c| c.size else 0);
        _ = self.buf_cache.remove(addr);
        if (self.weight_budget) |*wb| _ = wb.remove(addr);
    }

    /// Return a weight buffer to the pool, or destroy it when there is no pool
    /// or the pool is full.
    fn releaseWeightBuffer(self: *VulkanBackend, buf: VkBuf, size: usize) void {
        if (size > 0) {
            if (self.buffer_pool) |*bp| {
                // A pooled buffer may still be referenced by commands recorded
                // but not yet submitted, and a later acquire hands it straight
                // back out. Flush first so the recycled buffer is genuinely idle.
                if (self.cmd_recording) self.submitPending();
                if (bp.release(buf, size) == null) return;
            }
        }
        self.destroyBuffer(buf);
    }

    /// See `Backend.setWeightBudget`.
    pub fn setWeightBudget(self: *VulkanBackend, bytes: usize, policy: backend_mod.WeightPolicy) void {
        if (self.weight_budget) |*wb| {
            for (wb.setBudget(bytes, &self.evict_scratch)) |victim| {
                if (self.buf_cache.get(victim)) |c| self.dropWeight(victim, c.vk_buf);
            }
            // Shrinking means giving memory back, so a pool holding idle buffers
            // works against the request. Destroy them for real.
            if (self.buffer_pool) |*bp| {
                var drain_buf: [backend_mod.buffer_pool_capacity]VkBuf = undefined;
                for (bp.drain(&drain_buf)) |b| self.destroyBuffer(b);
            }
            return;
        }
        if (bytes == 0) return;
        self.weight_budget = backend_mod.WeightBudget.init(
            self.budget_allocator,
            backend_mod.weight_budget_capacity,
            bytes,
        ) catch |err| {
            std.log.warn("Vulkan weight budget disabled ({t}); weights stay resident", .{err});
            return;
        };
        self.weight_budget.?.policy = policy;
        // Only useful with a budget: without eviction no buffer is ever freed.
        self.buffer_pool = backend_mod.BufferPool(VkBuf).init(
            self.budget_allocator,
            backend_mod.buffer_pool_capacity,
        ) catch |err| {
            std.log.warn("Vulkan buffer pool disabled ({t}); every eviction re-creates its buffer", .{err});
            return;
        };
    }

    pub fn weightResidency(self: *VulkanBackend) backend_mod.WeightResidency {
        if (self.weight_budget) |*wb| return .{ .resident = wb.used_bytes, .evictions = wb.evictions };
        return .{};
    }

    fn uploadBuffer(self: *VulkanBackend, mem: VkDeviceMemory, data: [*]const u8, size: usize) void {
        var mapped: ?*anyopaque = null;
        if (!vkCheck(self.vkMapMemory(self.device, mem, 0, size, 0, &mapped), "vkMapMemory(upload)"))
            @panic("vkMapMemory failed");
        const ptr = mapped orelse @panic("vkMapMemory returned null");
        @memcpy(@as([*]u8, @ptrCast(ptr))[0..size], data[0..size]);
        self.vkUnmapMemory(self.device, mem);
    }

    fn downloadF32(self: *VulkanBackend, mem: VkDeviceMemory, data: [*]f32, count: usize) void {
        // Ensure any pending GPU commands complete before reading from host-visible memory.
        // The deferred dispatch system records GPU work without executing it; reading
        // from a pooled buffer's host-mapped memory without a sync returns stale data.
        if (self.cmd_recording) self.submitPending();
        var mapped: ?*anyopaque = null;
        if (!vkCheck(self.vkMapMemory(self.device, mem, 0, count * @sizeOf(f32), 0, &mapped), "vkMapMemory(downloadF32)"))
            @panic("vkMapMemory failed");
        const ptr = mapped orelse @panic("vkMapMemory returned null");
        const src: [*]const f32 = @ptrCast(@alignCast(ptr));
        @memcpy(data[0..count], src[0..count]);
        self.vkUnmapMemory(self.device, mem);
    }

    // ── Dispatch helper ──────────────────────────────────────────

    /// Split large 1D grids across X/Y so vocab-sized GEMV stays within
    /// `max_workgroups_per_dim`. Shaders that index by workgroup must use
    /// `gl_WorkGroupID.y * 65535 + gl_WorkGroupID.x`. The last Y row is
    /// partial: X stays at `max_workgroups_per_dim` and the shader's
    /// `row < n` guard drops the overhang. Elementwise shaders index only
    /// `gl_GlobalInvocationID.x`, so callers chunk them (see `chunkCount`)
    /// and never pass a grid past one X row here.
    fn dispatchWorkgroups(self: *VulkanBackend, n_groups: u32) void {
        if (n_groups == 0) return;
        const gy = @divCeil(n_groups, max_workgroups_per_dim);
        const gx = @min(n_groups, max_workgroups_per_dim);
        self.vkCmdDispatch(self.cmd_buf, gx, gy, 1);
    }

    /// Dispatch a one-workgroup-per-row grid (GEMV, SDPA heads), splitting
    /// across Y once X saturates. Identical to `dispatchWorkgroups` today;
    /// kept separate so elementwise chunking never inherits Y semantics.
    fn dispatchRows(self: *VulkanBackend, n_rows: u32) void {
        self.dispatchWorkgroups(n_rows);
    }

    fn dispatch(self: *VulkanBackend, pipe: PipelineInfo, bufs: []const VkBuf, buf_sizes: []const usize, push_data: [*]const u8, push_size: u32, n_groups: u32) void {
        var buf_infos: [16]VkDescriptorBufferInfo = undefined;
        var writes: [16]VkWriteDescriptorSet = undefined;
        for (0..bufs.len) |i| {
            buf_infos[i] = .{
                .buffer = bufs[i].buf,
                .offset = bufs[i].offset,
                .range = @max(buf_sizes[i], 4),
            };
            writes[i] = .{
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .pNext = null,
                .dstSet = null,
                .dstBinding = @intCast(i),
                .dstArrayElement = 0,
                .descriptorCount = 1,
                .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                .pImageInfo = null,
                .pBufferInfo = &buf_infos[i],
                .pTexelBufferView = null,
            };
        }

        if (self.vkCmdPushDescriptorSet) |pushDesc| {
            // Deferred path: push descriptors into command buffer (no descriptor set reuse issues)
            if (!self.cmd_recording) {
                _ = self.vkResetCommandBuffer(self.cmd_buf, 0);
                _ = self.vkBeginCommandBuffer(self.cmd_buf, &.{
                    .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                    .pNext = null,
                    .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                    .pInheritanceInfo = null,
                });
                self.cmd_recording = true;
            } else {
                self.vkCmdPipelineBarrier(self.cmd_buf, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &VkMemoryBarrier{
                    .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                    .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                }, 0, null, 0, null);
            }

            self.vkCmdBindPipeline(self.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
            pushDesc(self.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.layout, 0, @intCast(bufs.len), &writes);
            self.vkCmdPushConstants(self.cmd_buf, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_size, push_data);
            self.dispatchWorkgroups(n_groups);
        } else {
            // Deferred path: allocate fresh descriptor set per dispatch, record into open command buffer
            var desc_set: VkDescriptorSet = null;
            const ds_ai = VkDescriptorSetAllocateInfo{
                .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                .pNext = null,
                .descriptorPool = self.desc_pool,
                .descriptorSetCount = 1,
                .pSetLayouts = &pipe.desc_layout,
            };
            if (self.vkAllocateDescriptorSets(self.device, &ds_ai, &desc_set) != VK_SUCCESS) {
                // Pool exhausted, flush pending work, reset pool, retry
                self.submitPending();
                _ = self.vkResetDescriptorPool(self.device, self.desc_pool, 0);
                if (self.vkAllocateDescriptorSets(self.device, &ds_ai, &desc_set) != VK_SUCCESS)
                    @panic("Vulkan descriptor pool exhausted");
            }
            for (0..bufs.len) |i| writes[i].dstSet = desc_set;
            self.vkUpdateDescriptorSets(self.device, @intCast(bufs.len), &writes, 0, null);

            if (!self.cmd_recording) {
                _ = self.vkResetCommandBuffer(self.cmd_buf, 0);
                _ = self.vkBeginCommandBuffer(self.cmd_buf, &.{
                    .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                    .pNext = null,
                    .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                    .pInheritanceInfo = null,
                });
                self.cmd_recording = true;
            } else {
                self.vkCmdPipelineBarrier(self.cmd_buf, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &VkMemoryBarrier{
                    .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                    .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                }, 0, null, 0, null);
            }

            self.vkCmdBindPipeline(self.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
            self.vkCmdBindDescriptorSets(self.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.layout, 0, 1, &desc_set, 0, null);
            self.vkCmdPushConstants(self.cmd_buf, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_size, push_data);
            self.dispatchWorkgroups(n_groups);
        }
    }

    /// Check a Vulkan API return code and log errors. Returns true on success (rc == 0/VK_SUCCESS).
    fn vkCheck(rc: c_int, comptime op: []const u8) bool {
        if (rc == 0) return true;
        // VK_ERROR_DEVICE_LOST (-4): named here because the fence wait in
        // submitPending is where a lost device surfaces as its only signal.
        if (rc == -4) std.log.err("Vulkan {s} failed: device lost (VK_ERROR_DEVICE_LOST)", .{op}) else std.log.err("Vulkan {s} failed: VkResult {d}", .{ op, rc });
        return false;
    }

    fn submitPending(self: *VulkanBackend) void {
        if (!self.cmd_recording) return;
        // A failed end, submit or fence wait (device lost, out of memory)
        // means the recorded dispatches never ran. Continuing would reset
        // the descriptor pool and release pooled buffers as if it had, and
        // the caller would read host memory that still holds the previous
        // token's values. Fail closed, as with a missing kernel.
        if (!vkCheck(self.vkEndCommandBuffer(self.cmd_buf), "vkEndCommandBuffer"))
            @panic("Vulkan vkEndCommandBuffer failed, recorded dispatches did not run");
        if (!vkCheck(self.vkResetFences(self.device, 1, &self.fence), "vkResetFences"))
            @panic("Vulkan vkResetFences failed, cannot submit");
        if (!vkCheck(self.vkQueueSubmit(self.queue, 1, &.{
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .pNext = null,
            .waitSemaphoreCount = 0,
            .pWaitSemaphores = null,
            .pWaitDstStageMask = null,
            .commandBufferCount = 1,
            .pCommandBuffers = &self.cmd_buf,
            .signalSemaphoreCount = 0,
            .pSignalSemaphores = null,
        }, self.fence), "vkQueueSubmit"))
            @panic("Vulkan vkQueueSubmit failed, recorded dispatches did not run");
        if (!vkCheck(self.vkWaitForFences(self.device, 1, &self.fence, VK_TRUE, ~@as(u64, 0)), "vkWaitForFences"))
            @panic("Vulkan vkWaitForFences failed, device lost or hung");
        self.cmd_recording = false;
        // Free all per-dispatch descriptor sets at once
        _ = self.vkResetDescriptorPool(self.device, self.desc_pool, 0);
        for (self.act_pool[0..self.act_pool_count]) |*e| {
            if (e.release_on_submit) {
                e.release_on_submit = false;
                e.in_use = false;
            }
        }
    }

    // ── Weight size helper ──────────────────────────────────────

    const weightBytes = backend_mod.weightBytes;

    // ── Backend interface ────────────────────────────────────────

    /// y[n] = W[n,k] @ x[k]. Native GPU dispatch for supported dtypes.
    pub fn gemv(self: *VulkanBackend, x: [*]const f32, w: TensorData, y: [*]f32, n: usize, k: usize) void {
        if (n == 0) return;
        const pipe = switch (w.dtype) {
            .f32 => self.pipe_gemv_f32,
            .q8_0 => self.pipe_gemv_q8_0,
            .q4_0 => self.pipe_gemv_q4_0,
            .q4_1 => self.pipe_gemv_q4_1,
            .q5_0 => self.pipe_gemv_q5_0,
            .q2_k => self.pipe_gemv_q2_k,
            .q3_k => self.pipe_gemv_q3_k,
            .iq4_nl => self.pipe_gemv_iq4_nl,
            .iq4_xs => self.pipe_gemv_iq4_xs,
            .bf16 => self.pipe_gemv_bf16,
            .f16 => self.pipe_gemv_f16,
            .q4_k => self.pipe_gemv_q4_k,
            .q5_k => self.pipe_gemv_q5_k,
            .q6_k => self.pipe_gemv_q6_k,
            .fp8_e4m3 => self.pipe_gemv_fp8_e4m3,
            .fp8_e5m2 => self.pipe_gemv_fp8_e5m2,
            .tq1_0 => self.pipe_gemv_tq1_0,
            .tq2_0 => self.pipe_gemv_tq2_0,
            .iq2_xxs, .iq2_xs, .iq2_s, .iq3_xxs, .iq3_s, .iq1_s, .iq1_m => @panic("Vulkan GEMV: IQ2/IQ3/IQ1 codebook types not yet implemented, add a GPU shader"),
            else => std.debug.panic("Vulkan GEMV: unsupported dtype {t}, add a GPU shader", .{w.dtype}),
        };

        const x_sz = k * @sizeOf(f32);
        const w_sz = weightBytes(w.dtype, n, k);
        const y_sz = n * @sizeOf(f32);

        const x_buf = self.getInputBuf(x, x_sz);
        const w_vk = self.getOrUpload(w.data, w_sz);
        const y_buf = self.getOutputBuf(y, y_sz);

        const params = [2]u32{ @intCast(n), @intCast(k) };
        const bufs = [_]VkBuf{ x_buf, w_vk, y_buf };
        const sizes = [_]usize{ x_sz, w_sz, y_sz };
        self.dispatch(pipe, &bufs, &sizes, @ptrCast(&params), 8, @intCast(n));
    }

    /// output[i] = input[i] * weight[i] * rsqrt(sum_sq / n + eps)
    pub fn rmsNorm(self: *VulkanBackend, input: [*]const f32, weight: [*]const f32, output: [*]f32, n: usize, eps: f32) void {
        if (n == 0) return;
        const sz = n * @sizeOf(f32);
        const in_buf = self.getInputBuf(input, sz);
        const w_vk = self.getOrUpload(@ptrCast(weight), sz);
        const o_buf = self.getOutputBuf(output, sz);

        const params = extern struct { n_val: u32, eps_val: f32 }{ .n_val = @intCast(n), .eps_val = eps };
        const bufs = [_]VkBuf{ in_buf, w_vk, o_buf };
        const sizes = [_]usize{ sz, sz, sz };
        self.dispatch(self.pipe_rms_norm, &bufs, &sizes, @ptrCast(&params), 8, 1);
    }

    /// SiLU activation: output[i] = input[i] * sigmoid(input[i])
    pub fn silu(self: *VulkanBackend, input: [*]const f32, output: [*]f32, n: usize) void {
        if (n == 0) return;
        const sz = n * @sizeOf(f32);
        const a_buf = self.getInputBuf(input, sz);
        const o_buf = self.getOutputBuf(output, sz);

        var off: usize = 0;
        while (off < n) {
            const chunk = @min(n - off, max_elems_per_dispatch);
            const params = [1]u32{@intCast(chunk)};
            const csz = chunk * @sizeOf(f32);
            const bufs = [_]VkBuf{ .{ .buf = a_buf.buf, .mem = a_buf.mem, .offset = a_buf.offset + off * @sizeOf(f32) }, .{ .buf = o_buf.buf, .mem = o_buf.mem, .offset = o_buf.offset + off * @sizeOf(f32) } };
            const sizes = [_]usize{ csz, csz };
            self.dispatch(self.pipe_silu, &bufs, &sizes, @ptrCast(&params), 4, @intCast(@divCeil(chunk, workgroup_size)));
            off += chunk;
        }
    }

    /// GELU activation: output[i] = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    pub fn gelu(self: *VulkanBackend, input: [*]const f32, output: [*]f32, n: usize) void {
        if (n == 0) return;
        const sz = n * @sizeOf(f32);
        const a_buf = self.getInputBuf(input, sz);
        const o_buf = self.getOutputBuf(output, sz);

        var off: usize = 0;
        while (off < n) {
            const chunk = @min(n - off, max_elems_per_dispatch);
            const params = [1]u32{@intCast(chunk)};
            const csz = chunk * @sizeOf(f32);
            const bufs = [_]VkBuf{ .{ .buf = a_buf.buf, .mem = a_buf.mem, .offset = a_buf.offset + off * @sizeOf(f32) }, .{ .buf = o_buf.buf, .mem = o_buf.mem, .offset = o_buf.offset + off * @sizeOf(f32) } };
            const sizes = [_]usize{ csz, csz };
            self.dispatch(self.pipe_gelu, &bufs, &sizes, @ptrCast(&params), 4, @intCast(@divCeil(chunk, workgroup_size)));
            off += chunk;
        }
    }

    /// out[i] = a[i] + b[i]
    pub fn add(self: *VulkanBackend, a: [*]const f32, b: [*]const f32, out: [*]f32, n: usize) void {
        if (n == 0) return;
        const sz = n * @sizeOf(f32);
        const a_buf = self.getInputBuf(a, sz);
        const b_buf = self.getInputBuf(b, sz);
        const o_buf = self.getOutputBuf(out, sz);

        var off: usize = 0;
        while (off < n) {
            const chunk = @min(n - off, max_elems_per_dispatch);
            const params = [1]u32{@intCast(chunk)};
            const csz = chunk * @sizeOf(f32);
            const eoff = off * @sizeOf(f32);
            const bufs = [_]VkBuf{ .{ .buf = a_buf.buf, .mem = a_buf.mem, .offset = a_buf.offset + eoff }, .{ .buf = b_buf.buf, .mem = b_buf.mem, .offset = b_buf.offset + eoff }, .{ .buf = o_buf.buf, .mem = o_buf.mem, .offset = o_buf.offset + eoff } };
            const sizes = [_]usize{ csz, csz, csz };
            self.dispatch(self.pipe_add, &bufs, &sizes, @ptrCast(&params), 4, @intCast(@divCeil(chunk, workgroup_size)));
            off += chunk;
        }
    }

    /// Transposed GEMV for Q8_0 3D weights: y[out_dim] = W^T @ x[in_dim].
    /// W is stored as [in_dim rows, out_dim cols] in Q8_0 blocks.
    /// One workgroup per output element, threads stride over input rows.
    pub fn gemvT(self: *VulkanBackend, x: [*]const f32, w: [*]const u8, y: [*]f32, out_dim: usize, in_dim: usize) void {
        if (out_dim == 0) return;
        const blocks_per_row = @divCeil(out_dim, backend_mod.quant_block_elems);
        const row_bytes = blocks_per_row * backend_mod.q8_0_block_bytes;
        const x_sz = in_dim * @sizeOf(f32);
        const w_sz = in_dim * row_bytes;
        const y_sz = out_dim * @sizeOf(f32);

        self.syncHostRanges(&.{HostRange.of(x, x_sz)}, &.{HostRange.of(y, y_sz)});
        const x_buf = self.getPooledBuf(x_sz);
        defer self.releasePooledBuf(x_buf);
        const y_buf = self.getPooledBuf(y_sz);
        defer self.releasePooledBuf(y_buf);

        const w_vk = self.getOrUpload(@ptrCast(w), w_sz);

        self.uploadBuffer(x_buf.mem, @ptrCast(x), x_sz);

        const params = [2]u32{ @intCast(out_dim), @intCast(in_dim) };
        const bufs = [_]VkBuf{ x_buf, w_vk, y_buf };
        const sizes = [_]usize{ x_sz, w_sz, y_sz };
        self.dispatch(self.pipe_gemv_t_q8_0, &bufs, &sizes, @ptrCast(&params), 8, @intCast(out_dim));
        self.downloadF32(y_buf.mem, y, out_dim);
    }

    /// Scaled accumulate: dst[i] += src[i] * scale.
    pub fn addScaled(self: *VulkanBackend, src: [*]const f32, dst: [*]f32, scale: f32, n: usize) void {
        if (n == 0) return;
        const sz = n * @sizeOf(f32);
        const s_buf = self.getInputBuf(src, sz);
        const d_buf = self.getInPlaceBuf(dst, sz);
        const Params = extern struct { n: u32, scale: f32 };

        var off: usize = 0;
        while (off < n) {
            const chunk = @min(n - off, max_elems_per_dispatch);
            const params = Params{ .n = @intCast(chunk), .scale = scale };
            const csz = chunk * @sizeOf(f32);
            const eoff = off * @sizeOf(f32);
            const bufs = [_]VkBuf{ .{ .buf = s_buf.buf, .mem = s_buf.mem, .offset = s_buf.offset + eoff }, .{ .buf = d_buf.buf, .mem = d_buf.mem, .offset = d_buf.offset + eoff } };
            const sizes = [_]usize{ csz, csz };
            self.dispatch(self.pipe_add_scaled, &bufs, &sizes, @ptrCast(&params), @sizeOf(Params), @intCast(@divCeil(chunk, workgroup_size)));
            off += chunk;
        }
    }

    /// Fused rmsNorm + accumulate: b[i] += rmsNorm(a, weight, eps)[i].
    pub fn rmsNormAdd(self: *VulkanBackend, a: [*]const f32, weight: [*]const f32, b: [*]f32, n: usize, eps: f32) void {
        if (n == 0) return;
        const sz = n * @sizeOf(f32);
        const a_buf = self.getInputBuf(a, sz);
        const w_vk = self.getOrUpload(@ptrCast(weight), sz);
        const b_buf = self.getInPlaceBuf(b, sz);
        const Params = extern struct { n: u32, eps: f32 };
        const params = Params{ .n = @intCast(n), .eps = eps };
        const bufs = [_]VkBuf{ a_buf, w_vk, b_buf };
        const buf_sizes = [_]usize{ sz, sz, sz };
        self.dispatch(self.pipe_rms_norm_add, &bufs, &buf_sizes, @ptrCast(&params), @sizeOf(Params), 1);
    }

    /// Fused add + rmsNorm.
    pub fn addRmsNorm(self: *VulkanBackend, a: [*]f32, b: [*]const f32, weight: [*]const f32, output: [*]f32, n: usize, eps: f32) void {
        if (n == 0) return;
        const sz = n * @sizeOf(f32);
        const a_buf = self.getInPlaceBuf(a, sz);
        const b_buf = self.getInputBuf(b, sz);
        const w_vk = self.getOrUpload(@ptrCast(weight), sz);
        const o_buf = self.getOutputBuf(output, sz);
        const Params = extern struct { n: u32, eps: f32 };
        const params = Params{ .n = @intCast(n), .eps = eps };
        const bufs = [_]VkBuf{ a_buf, b_buf, w_vk, o_buf };
        const buf_sizes = [_]usize{ sz, sz, sz, sz };
        self.dispatch(self.pipe_add_rms_norm, &bufs, &buf_sizes, @ptrCast(&params), @sizeOf(Params), 1);
    }

    /// out[i] = a[i] * b[i]
    pub fn mul(self: *VulkanBackend, a: [*]const f32, b: [*]const f32, out: [*]f32, n: usize) void {
        if (n == 0) return;
        const sz = n * @sizeOf(f32);
        const a_buf = self.getInputBuf(a, sz);
        const b_buf = self.getInputBuf(b, sz);
        const o_buf = self.getOutputBuf(out, sz);

        var off: usize = 0;
        while (off < n) {
            const chunk = @min(n - off, max_elems_per_dispatch);
            const params = [1]u32{@intCast(chunk)};
            const csz = chunk * @sizeOf(f32);
            const eoff = off * @sizeOf(f32);
            const bufs = [_]VkBuf{ .{ .buf = a_buf.buf, .mem = a_buf.mem, .offset = a_buf.offset + eoff }, .{ .buf = b_buf.buf, .mem = b_buf.mem, .offset = b_buf.offset + eoff }, .{ .buf = o_buf.buf, .mem = o_buf.mem, .offset = o_buf.offset + eoff } };
            const sizes = [_]usize{ csz, csz, csz };
            self.dispatch(self.pipe_mul, &bufs, &sizes, @ptrCast(&params), 4, @intCast(@divCeil(chunk, workgroup_size)));
            off += chunk;
        }
    }

    /// In-place softmax. Single-dispatch fused kernel with subgroup reduction.
    pub fn softmax(self: *VulkanBackend, data: [*]f32, n: usize) void {
        if (n == 0) return;
        const sz = n * @sizeOf(f32);
        const d_buf = self.getInPlaceBuf(data, sz);

        const params = [1]u32{@intCast(n)};
        const bufs = [_]VkBuf{d_buf};
        const sizes = [_]usize{sz};
        self.dispatch(self.pipe_softmax, &bufs, &sizes, @ptrCast(&params), 4, 1);
    }

    /// Rotary Position Embedding (in-place).
    pub fn rope(self: *VulkanBackend, x: [*]f32, pos: usize, n_heads: usize, head_dim: usize, rope_dim: usize, theta: f32) void {
        if (n_heads == 0 or rope_dim == 0) return;
        const half_total = n_heads * (rope_dim / 2);
        // rope.comp indexes by gl_GlobalInvocationID.x only. Past one
        // dispatch the tail would never run; the shader has no element
        // offset, so oversized inputs take the CPU kernel (sync first).
        if (half_total > max_elems_per_dispatch) {
            self.sync();
            var cpu = CpuBackend{};
            cpu.rope(x, pos, n_heads, head_dim, rope_dim, theta);
            return;
        }
        const total = n_heads * head_dim;
        const sz = total * @sizeOf(f32);
        const x_buf = self.getInPlaceBuf(x, sz);

        const params = extern struct { pos: u32, n_heads: u32, head_dim: u32, rope_dim: u32, theta: f32 }{
            .pos = @intCast(pos),
            .n_heads = @intCast(n_heads),
            .head_dim = @intCast(head_dim),
            .rope_dim = @intCast(rope_dim),
            .theta = theta,
        };
        const grid = @divCeil(half_total, workgroup_size);
        const bufs = [_]VkBuf{x_buf};
        const sizes = [_]usize{sz};
        self.dispatch(self.pipe_rope, &bufs, &sizes, @ptrCast(&params), 20, @intCast(grid));
    }

    /// 3D multimodal RoPE. Discrete GPU path only handles T=H=W (text);
    /// vision positions fall back to the CPU kernel (Metal does the same).
    pub fn ropeMrope(self: *VulkanBackend, x: [*]f32, t_pos: usize, h_pos: usize, w_pos: usize, n_heads: usize, head_dim: usize, rope_dim: usize, theta: f32) void {
        if (t_pos == h_pos and h_pos == w_pos) {
            self.rope(x, t_pos, n_heads, head_dim, rope_dim, theta);
            return;
        }
        self.sync();
        var cpu = CpuBackend{};
        cpu.ropeMrope(x, t_pos, h_pos, w_pos, n_heads, head_dim, rope_dim, theta);
    }

    /// Embedding lookup via GPU shader (eliminates CPU fallback).
    pub fn embLookup(self: *VulkanBackend, table: TensorData, token_id: u32, output: [*]f32, dim: usize) void {
        if (dim == 0) return;
        // embedding.comp indexes by gl_GlobalInvocationID.x only; a dim
        // past one dispatch would leave the row tail unwritten.
        if (dim > max_elems_per_dispatch) {
            self.sync();
            @import("kernels/cpu/embedding.zig").embLookup(table.data, table.dtype, token_id, output, dim);
            return;
        }
        const output_sz = dim * @sizeOf(f32);
        self.syncHostRanges(&.{}, &.{HostRange.of(output, output_sz)});
        const dtype_id: u32 = switch (table.dtype) {
            .f32 => 0,
            .bf16 => 1,
            .f16 => 2,
            else => {
                @import("kernels/cpu/embedding.zig").embLookup(table.data, table.dtype, token_id, output, dim);
                return;
            },
        };
        const bytes_per_elem: usize = switch (table.dtype) {
            .f32 => 4,
            .bf16, .f16 => 2,
            else => 4,
        };
        // Upload only the indexed row, as row 0 of a pooled buffer. The
        // embLookup contract carries no row count, and caching a prefix sized
        // by token id re-created and re-uploaded the table on every new
        // largest id during decode.
        const row_sz = dim * bytes_per_elem;
        const row_buf = self.getPooledBuf(row_sz);
        defer self.releasePooledBuf(row_buf);
        self.uploadBuffer(row_buf.mem, table.data + @as(usize, token_id) * row_sz, row_sz);

        const token_id_sz = @sizeOf(u32);
        const token_id_buf = self.getPooledBuf(token_id_sz);
        defer self.releasePooledBuf(token_id_buf);
        const output_buf = self.getPooledBuf(output_sz);
        defer self.releasePooledBuf(output_buf);

        const row_index: u32 = 0;
        self.uploadBuffer(token_id_buf.mem, @ptrCast(&row_index), token_id_sz);

        const Params = extern struct { vocab_size_val: u32, n_embd_val: u32, dtype_val: u32 };
        const params = Params{ .vocab_size_val = 0, .n_embd_val = @intCast(dim), .dtype_val = dtype_id };

        const bufs = [_]VkBuf{ token_id_buf, row_buf, output_buf };
        const sizes = [_]usize{ token_id_sz, row_sz, output_sz };
        const n_groups = @divCeil(dim, workgroup_size);

        self.dispatch(self.pipe_embedding, &bufs, &sizes, @ptrCast(&params), @sizeOf(Params), @intCast(n_groups));
        self.downloadF32(output_buf.mem, output, dim);
    }

    /// Causal 1D convolution with SiLU activation for SSM models (Qwen3.5, Nemotron).
    /// Uses GPU shader to eliminate CPU fallback.
    pub fn causalConv1dSilu(
        self: *VulkanBackend,
        conv_out: [*]f32,
        conv_state: [*]f32,
        conv_in: [*]const f32,
        conv_w: [*]const f32,
        conv_b: ?[*]const f32,
        conv_ch: usize,
        d_conv: usize,
    ) void {
        if (conv_ch == 0 or d_conv == 0) return;
        // conv1d.comp indexes by gl_GlobalInvocationID.x only and takes no
        // element offset; oversized channel counts take the CPU kernel.
        if (conv_ch > max_elems_per_dispatch) {
            self.sync();
            @import("../ops/ssm.zig").causalConv1dSilu(conv_out, conv_state, conv_in, conv_w, conv_b, conv_ch, d_conv);
            return;
        }
        const conv_ch_sz = conv_ch * @sizeOf(f32);
        const state_sz = (d_conv - 1) * conv_ch * @sizeOf(f32);
        const conv_w_sz = d_conv * conv_ch * @sizeOf(f32);

        const input_buf = self.getPooledBuf(conv_ch_sz);
        defer self.releasePooledBuf(input_buf);
        const state_buf = self.getPooledBuf(state_sz);
        defer self.releasePooledBuf(state_buf);
        const output_buf = self.getPooledBuf(conv_ch_sz);
        defer self.releasePooledBuf(output_buf);
        const conv_w_buf = self.getOrUpload(@ptrCast(conv_w), conv_w_sz);

        // Bias buffer, use zeros if no bias
        const bias_vk = if (conv_b) |b| self.getOrUpload(@ptrCast(b), conv_ch_sz) else self.getOrUpload(@ptrCast(&conv_missing_bias_zero), @sizeOf(f32));

        self.uploadBuffer(input_buf.mem, @ptrCast(conv_in), conv_ch_sz);
        self.uploadBuffer(state_buf.mem, @ptrCast(conv_state), state_sz);

        const Params = extern struct { conv_ch_val: u32, d_conv_val: u32, has_bias: u32 };
        const params = Params{
            .conv_ch_val = @intCast(conv_ch),
            .d_conv_val = @intCast(d_conv),
            .has_bias = if (conv_b != null) 1 else 0,
        };

        const bufs = [_]VkBuf{ input_buf, state_buf, conv_w_buf, output_buf, bias_vk };
        const sizes = [_]usize{ conv_ch_sz, state_sz, conv_w_sz, conv_ch_sz, if (conv_b != null) conv_ch_sz else @sizeOf(f32) };
        const n_groups = @divCeil(conv_ch, workgroup_size);

        self.dispatch(self.pipe_conv1d, &bufs, &sizes, @ptrCast(&params), @sizeOf(Params), @intCast(n_groups));
        // Download result (downloadF32 submits pending work first)
        self.downloadF32(output_buf.mem, conv_out, conv_ch);

        // Update ring buffer state on CPU (shift rows left, append new input)
        const hist = d_conv - 1;
        if (hist > 1) {
            for (0..hist - 1) |p| {
                @memcpy(conv_state[p * conv_ch ..][0..conv_ch], conv_state[(p + 1) * conv_ch ..][0..conv_ch]);
            }
        }
        @memcpy(conv_state[(hist - 1) * conv_ch ..][0..conv_ch], conv_in[0..conv_ch]);
    }

    /// L2 normalize in-place. Single-dispatch fused kernel.
    pub fn l2Norm(self: *VulkanBackend, x: [*]f32, n: usize, eps: f32) void {
        if (n == 0) return;
        const sz = n * @sizeOf(f32);
        const x_buf = self.getInPlaceBuf(x, sz);

        const params = extern struct { n_val: u32, eps_val: f32 }{ .n_val = @intCast(n), .eps_val = eps };
        const bufs = [_]VkBuf{x_buf};
        const sizes = [_]usize{sz};
        self.dispatch(self.pipe_l2_norm, &bufs, &sizes, @ptrCast(&params), 8, 1);
    }

    /// NVFP4 SafeTensors GEMV.
    pub fn gemvNvfp4St(self: *VulkanBackend, x: [*]const f32, w_packed: [*]const u8, w_scale: [*]const u8, y: [*]f32, n: usize, k: usize) void {
        if (n == 0) return;
        const x_sz = std.math.mul(usize, k, @sizeOf(f32)) catch @panic("Vulkan gemvNvfp4St: size overflows usize");
        const nk = std.math.mul(usize, n, k) catch @panic("Vulkan gemvNvfp4St: size overflows usize");
        const w_sz = nk / 2;
        const s_sz = nk / 16;
        const y_sz = std.math.mul(usize, n, @sizeOf(f32)) catch @panic("Vulkan gemvNvfp4St: size overflows usize");
        self.syncHostRanges(&.{HostRange.of(x, x_sz)}, &.{HostRange.of(y, y_sz)});
        const x_pool = self.getPooledBuf(x_sz);
        defer self.releasePooledBuf(x_pool);
        const w_vk = self.getOrUpload(@ptrCast(w_packed), w_sz);
        const s_vk = self.getOrUpload(@ptrCast(w_scale), s_sz);
        const y_pool = self.getPooledBuf(y_sz);
        defer self.releasePooledBuf(y_pool);
        self.uploadBuffer(x_pool.mem, @ptrCast(x), x_sz);
        const params = [2]u32{ @intCast(n), @intCast(k) };
        const bufs = [_]VkBuf{ x_pool, w_vk, s_vk, y_pool };
        const sizes = [_]usize{ x_sz, w_sz, s_sz, y_sz };
        self.dispatch(self.pipe_gemv_nvfp4_st, &bufs, &sizes, @ptrCast(&params), 8, @intCast(n));
        self.downloadF32(y_pool.mem, y, n);
    }

    /// MLX affine quantized GEMV. Only the 4-bit, group-64 shader exists on
    /// Vulkan; any other bit width or group size panics.
    pub fn gemvMlxQ(self: *VulkanBackend, x: [*]const f32, w_packed: [*]const u8, w_scales: [*]const u8, w_biases: [*]const u8, y: [*]f32, n: usize, k: usize, bits: u32, gs: u32) void {
        if (n == 0) return;
        if (bits != 4 or gs != mlx_ops.mlx_group_size)
            std.debug.panic("Vulkan MLX GEMV: no shader for bits={d} group_size={d} (only 4-bit, group {d})", .{ bits, gs, mlx_ops.mlx_group_size });
        const x_sz = std.math.mul(usize, k, @sizeOf(f32)) catch @panic("Vulkan gemvMlxQ: size overflows usize");
        const gpr = @divCeil(k, mlx_ops.mlx_group_size);
        const wpr = gpr * mlx_ops.mlx_group_size * bits / @bitSizeOf(u32);
        const w_sz = std.math.mul(usize, std.math.mul(usize, n, wpr) catch @panic("Vulkan gemvMlxQ: size overflows usize"), @sizeOf(u32)) catch @panic("Vulkan gemvMlxQ: size overflows usize");
        const s_sz = std.math.mul(usize, n, gpr * @sizeOf(u16)) catch @panic("Vulkan gemvMlxQ: size overflows usize");
        const b_sz = s_sz;
        const y_sz = std.math.mul(usize, n, @sizeOf(f32)) catch @panic("Vulkan gemvMlxQ: size overflows usize");
        self.syncHostRanges(&.{HostRange.of(x, x_sz)}, &.{HostRange.of(y, y_sz)});
        const x_pool = self.getPooledBuf(x_sz);
        defer self.releasePooledBuf(x_pool);
        const w_vk = self.getOrUpload(@ptrCast(w_packed), w_sz);
        const s_vk = self.getOrUpload(@ptrCast(w_scales), s_sz);
        const b_vk = self.getOrUpload(@ptrCast(w_biases), b_sz);
        const y_pool = self.getPooledBuf(y_sz);
        defer self.releasePooledBuf(y_pool);
        self.uploadBuffer(x_pool.mem, @ptrCast(x), x_sz);
        const params = [2]u32{ @intCast(n), @intCast(k) };
        const bufs = [_]VkBuf{ x_pool, w_vk, s_vk, b_vk, y_pool };
        const buf_sizes = [_]usize{ x_sz, w_sz, s_sz, b_sz, y_sz };
        self.dispatch(self.pipe_gemv_mlx_q4, &bufs, &buf_sizes, @ptrCast(&params), 8, @intCast(n));
        self.downloadF32(y_pool.mem, y, n);
    }
    pub fn gemvMlxQGpu(self: *VulkanBackend, x: [*]const f32, w: [*]const u8, s: [*]const u8, b: [*]const u8, y: [*]f32, n: usize, k: usize, bits: u32, gs: u32) void {
        if (n == 0) return;
        self.gemvMlxQ(x, w, s, b, y, n, k, bits, gs);
    }

    /// MXFP4 SafeTensors GEMV. `gs` is 16 (NVIDIA) or 32 (MLX MoE experts).
    /// Weights are uploaded through the activation pool, not the weight cache,
    /// so SSD-streamed expert slices at reused host addresses stay coherent.
    pub fn gemvMxfp4St(self: *VulkanBackend, x: [*]const f32, w_packed: [*]const u8, w_scale: [*]const u8, y: [*]f32, n: usize, k: usize, gs: usize, sf: mlx_ops.Mxfp4ScaleFormat) void {
        if (n == 0) return;
        const group_size: u32 = @intCast(@max(gs, mxfp4_min_group_size));
        const gpr = (std.math.add(usize, k, @as(usize, group_size) - 1) catch @panic("Vulkan gemvMxfp4St: size overflows usize")) / @as(usize, group_size);
        const wpg = @as(usize, group_size) / 8;
        const x_sz = std.math.mul(usize, k, @sizeOf(f32)) catch @panic("Vulkan gemvMxfp4St: size overflows usize");
        const w_sz = std.math.mul(usize, std.math.mul(usize, n, gpr) catch @panic("Vulkan gemvMxfp4St: size overflows usize"), wpg * @sizeOf(u32)) catch @panic("Vulkan gemvMxfp4St: size overflows usize");
        const s_sz = @max(std.math.mul(usize, n, gpr) catch @panic("Vulkan gemvMxfp4St: size overflows usize"), 4);
        const y_sz = std.math.mul(usize, n, @sizeOf(f32)) catch @panic("Vulkan gemvMxfp4St: size overflows usize");
        self.syncHostRanges(&.{HostRange.of(x, x_sz)}, &.{HostRange.of(y, y_sz)});
        const x_pool = self.getPooledBuf(x_sz);
        defer self.releasePooledBuf(x_pool);
        const w_pool = self.getPooledBuf(w_sz);
        defer self.releasePooledBuf(w_pool);
        const s_pool = self.getPooledBuf(s_sz);
        defer self.releasePooledBuf(s_pool);
        const y_pool = self.getPooledBuf(y_sz);
        defer self.releasePooledBuf(y_pool);
        self.uploadBuffer(x_pool.mem, @ptrCast(x), x_sz);
        self.uploadBuffer(w_pool.mem, w_packed, w_sz);
        self.uploadBuffer(s_pool.mem, w_scale, s_sz);
        const scale_fmt: u32 = if (sf == .e8m0) mxfp4_scale_e8m0 else mxfp4_scale_e4m3;
        const params = [4]u32{ @intCast(n), @intCast(k), group_size, scale_fmt };
        const bufs = [_]VkBuf{ x_pool, w_pool, s_pool, y_pool };
        const sizes = [_]usize{ x_sz, w_sz, s_sz, y_sz };
        self.dispatch(self.pipe_gemv_mxfp4_st, &bufs, &sizes, @ptrCast(&params), mxfp4_push_bytes, @intCast(n));
        self.downloadF32(y_pool.mem, y, n);
    }
    pub fn gemvMxfp4StGpu(self: *VulkanBackend, x: [*]const f32, w: [*]const u8, s: [*]const u8, y: [*]f32, n: usize, k: usize, gs: usize, sf: mlx_ops.Mxfp4ScaleFormat) void {
        if (n == 0) return;
        self.gemvMxfp4St(x, w, s, y, n, k, gs, sf);
    }

    /// GPTQ INT4 GEMV on Vulkan GPU.
    pub fn gemvGptq(self: *VulkanBackend, x: [*]const f32, qweight: [*]const u32, scales: [*]const u16, qzeros: [*]const u32, y: [*]f32, n: usize, k: usize, group_size: u32) void {
        if (n == 0) return;
        const words_per_row = k / 8;
        const n_groups = @divCeil(k, group_size);
        const x_sz = k * @sizeOf(f32);
        const w_sz = n * words_per_row * @sizeOf(u32);
        const s_sz = n * n_groups * @sizeOf(u16);
        const z_sz = n_groups * ((n + 7) / 8) * @sizeOf(u32);
        const y_sz = n * @sizeOf(f32);

        self.syncHostRanges(&.{HostRange.of(x, x_sz)}, &.{HostRange.of(y, y_sz)});
        const x_pool = self.getPooledBuf(x_sz);
        defer self.releasePooledBuf(x_pool);
        const w_vk = self.getOrUpload(@ptrCast(qweight), w_sz);
        const s_vk = self.getOrUpload(@ptrCast(scales), s_sz);
        const z_vk = self.getOrUpload(@ptrCast(qzeros), z_sz);
        const y_pool = self.getPooledBuf(y_sz);
        defer self.releasePooledBuf(y_pool);
        self.uploadBuffer(x_pool.mem, @ptrCast(x), x_sz);

        const params = [3]u32{ @intCast(n), @intCast(k), group_size };
        const bufs = [_]VkBuf{ x_pool, w_vk, s_vk, z_vk, y_pool };
        const sizes = [_]usize{ x_sz, w_sz, s_sz, z_sz, y_sz };
        self.dispatch(self.pipe_gemv_gptq, &bufs, &sizes, @ptrCast(&params), 12, @intCast(n));
        self.downloadF32(y_pool.mem, y, n);
    }

    /// AWQ INT4 GEMV on Vulkan GPU.
    pub fn gemvAwq(self: *VulkanBackend, x: [*]const f32, qweight: [*]const u32, scales: [*]const u16, qzeros: [*]const u32, y: [*]f32, n: usize, k: usize, group_size: u32) void {
        if (n == 0) return;
        const n_groups = @divCeil(k, group_size);
        const x_sz = k * @sizeOf(f32);
        const w_sz = k * (n / 8) * @sizeOf(u32);
        const s_sz = n_groups * n * @sizeOf(u16);
        const z_sz = n_groups * (n / 8) * @sizeOf(u32);
        const y_sz = n * @sizeOf(f32);

        self.syncHostRanges(&.{HostRange.of(x, x_sz)}, &.{HostRange.of(y, y_sz)});
        const x_pool = self.getPooledBuf(x_sz);
        defer self.releasePooledBuf(x_pool);
        const w_vk = self.getOrUpload(@ptrCast(qweight), w_sz);
        const s_vk = self.getOrUpload(@ptrCast(scales), s_sz);
        const z_vk = self.getOrUpload(@ptrCast(qzeros), z_sz);
        const y_pool = self.getPooledBuf(y_sz);
        defer self.releasePooledBuf(y_pool);
        self.uploadBuffer(x_pool.mem, @ptrCast(x), x_sz);

        const params = [3]u32{ @intCast(n), @intCast(k), group_size };
        const bufs = [_]VkBuf{ x_pool, w_vk, s_vk, z_vk, y_pool };
        const sizes = [_]usize{ x_sz, w_sz, s_sz, z_sz, y_sz };
        self.dispatch(self.pipe_gemv_awq, &bufs, &sizes, @ptrCast(&params), 12, @intCast(n));
        self.downloadF32(y_pool.mem, y, n);
    }

    /// HQQ INT4 GEMV on Vulkan GPU.
    /// w_q: packed uint8 nibbles [n * k/2], scale/zero: bf16 packed two-per-u32 [n * k/group_size].
    pub fn gemvHqq(self: *VulkanBackend, x: [*]const f32, w_q: [*]const u8, scale: [*]const u8, zero: [*]const u8, y: [*]f32, n: usize, k: usize, group_size: u32) void {
        if (n == 0) return;
        const n_groups = @divCeil(k, group_size);
        const x_sz = k * @sizeOf(f32);
        const wq_sz = n * (k / 2); // bytes: 2 nibbles per byte
        const sq_sz = n * n_groups * @sizeOf(u16); // bf16 scale array
        const zr_sz = n * n_groups * @sizeOf(u16); // bf16 zero  array
        const y_sz = n * @sizeOf(f32);

        self.syncHostRanges(&.{HostRange.of(x, x_sz)}, &.{HostRange.of(y, y_sz)});
        const x_pool = self.getPooledBuf(x_sz);
        defer self.releasePooledBuf(x_pool);
        const wq_vk = self.getOrUpload(@ptrCast(w_q), wq_sz);
        const sc_vk = self.getOrUpload(@ptrCast(scale), sq_sz);
        const zr_vk = self.getOrUpload(@ptrCast(zero), zr_sz);
        const y_pool = self.getPooledBuf(y_sz);
        defer self.releasePooledBuf(y_pool);
        self.uploadBuffer(x_pool.mem, @ptrCast(x), x_sz);

        const params = [3]u32{ @intCast(n), @intCast(k), group_size };
        const bufs = [_]VkBuf{ x_pool, wq_vk, sc_vk, zr_vk, y_pool };
        const sizes = [_]usize{ x_sz, wq_sz, sq_sz, zr_sz, y_sz };
        self.dispatch(self.pipe_gemv_hqq, &bufs, &sizes, @ptrCast(&params), 12, @intCast(n));
        self.downloadF32(y_pool.mem, y, n);
    }

    /// In-place sigmoid-gated multiply.
    pub fn sigmoidMul(self: *VulkanBackend, data: [*]f32, gate: [*]const f32, n: usize) void {
        if (n == 0) return;
        const sz = n * @sizeOf(f32);
        const d_buf = self.getInPlaceBuf(data, sz);
        const g_buf = self.getInputBuf(gate, sz);

        var off: usize = 0;
        while (off < n) {
            const chunk = @min(n - off, max_elems_per_dispatch);
            const params = [1]u32{@intCast(chunk)};
            const csz = chunk * @sizeOf(f32);
            const eoff = off * @sizeOf(f32);
            const bufs = [_]VkBuf{ .{ .buf = d_buf.buf, .mem = d_buf.mem, .offset = d_buf.offset + eoff }, .{ .buf = g_buf.buf, .mem = g_buf.mem, .offset = g_buf.offset + eoff } };
            const sizes = [_]usize{ csz, csz };
            self.dispatch(self.pipe_sigmoid_mul, &bufs, &sizes, @ptrCast(&params), 4, @intCast(@divCeil(chunk, workgroup_size)));
            off += chunk;
        }
    }

    /// Fused SiLU + multiply.
    pub fn siluMul(self: *VulkanBackend, a: [*]const f32, b: [*]const f32, out: [*]f32, n: usize) void {
        if (n == 0) return;
        const sz = n * @sizeOf(f32);
        const a_buf = self.getInputBuf(a, sz);
        const b_buf = self.getInputBuf(b, sz);
        const o_buf = self.getOutputBuf(out, sz);

        var off: usize = 0;
        while (off < n) {
            const chunk = @min(n - off, max_elems_per_dispatch);
            const params = [1]u32{@intCast(chunk)};
            const csz = chunk * @sizeOf(f32);
            const eoff = off * @sizeOf(f32);
            const bufs = [_]VkBuf{ .{ .buf = a_buf.buf, .mem = a_buf.mem, .offset = a_buf.offset + eoff }, .{ .buf = b_buf.buf, .mem = b_buf.mem, .offset = b_buf.offset + eoff }, .{ .buf = o_buf.buf, .mem = o_buf.mem, .offset = o_buf.offset + eoff } };
            const sizes = [_]usize{ csz, csz, csz };
            self.dispatch(self.pipe_silu_mul, &bufs, &sizes, @ptrCast(&params), 4, @intCast(@divCeil(chunk, workgroup_size)));
            off += chunk;
        }
    }

    /// SwiGLU with clamped gate/up values to [-10, 10] (prevents exp overflow in SiLU).
    /// Sync first so GPU-written activations are visible; match CpuBackend clamp.
    pub fn clampedSiluMul(self: *VulkanBackend, gate: [*]const f32, up: [*]const f32, out: [*]f32, n: usize) void {
        self.sync();
        var cpu = CpuBackend{};
        cpu.clampedSiluMul(gate, up, out, n);
    }

    /// Fused GELU + multiply.
    pub fn geluMul(self: *VulkanBackend, a: [*]const f32, b: [*]const f32, out: [*]f32, n: usize) void {
        if (n == 0) return;
        const sz = n * @sizeOf(f32);
        const a_buf = self.getInputBuf(a, sz);
        const b_buf = self.getInputBuf(b, sz);
        const o_buf = self.getOutputBuf(out, sz);

        var off: usize = 0;
        while (off < n) {
            const chunk = @min(n - off, max_elems_per_dispatch);
            const params = [1]u32{@intCast(chunk)};
            const csz = chunk * @sizeOf(f32);
            const eoff = off * @sizeOf(f32);
            const bufs = [_]VkBuf{ .{ .buf = a_buf.buf, .mem = a_buf.mem, .offset = a_buf.offset + eoff }, .{ .buf = b_buf.buf, .mem = b_buf.mem, .offset = b_buf.offset + eoff }, .{ .buf = o_buf.buf, .mem = o_buf.mem, .offset = o_buf.offset + eoff } };
            const sizes = [_]usize{ csz, csz, csz };
            self.dispatch(self.pipe_gelu_mul, &bufs, &sizes, @ptrCast(&params), 4, @intCast(@divCeil(chunk, workgroup_size)));
            off += chunk;
        }
    }

    /// In-place per-head rmsNorm.
    pub fn rmsNormMulti(self: *VulkanBackend, data: [*]f32, weight: [*]const f32, n_heads: usize, head_dim: usize, eps: f32) void {
        if (n_heads == 0 or head_dim == 0) return;
        const total = n_heads * head_dim;
        const sz = total * @sizeOf(f32);
        const wsz = head_dim * @sizeOf(f32);
        self.syncHostRanges(&.{ HostRange.of(data, sz), HostRange.of(weight, wsz) }, &.{HostRange.of(data, sz)});
        const d_buf = self.getPooledBuf(sz);
        defer self.releasePooledBuf(d_buf);
        const w_buf = self.getPooledBuf(wsz);
        defer self.releasePooledBuf(w_buf);
        self.uploadBuffer(d_buf.mem, @ptrCast(data), sz);
        self.uploadBuffer(w_buf.mem, @ptrCast(weight), wsz);
        const params = extern struct { n_heads: u32, head_dim: u32, eps: f32 }{
            .n_heads = @intCast(n_heads),
            .head_dim = @intCast(head_dim),
            .eps = eps,
        };
        const bufs = [_]VkBuf{ d_buf, w_buf };
        const sizes = [_]usize{ sz, wsz };
        self.dispatch(self.pipe_rms_norm_multi, &bufs, &sizes, @ptrCast(&params), 12, @intCast(n_heads));
        self.downloadF32(d_buf.mem, data, total);
    }

    /// Deinterleave paired data into two separate output buffers.
    pub fn deinterleave(self: *VulkanBackend, input: [*]const f32, out_a: [*]f32, out_b: [*]f32, stride: usize, n_pairs: usize) void {
        if (n_pairs == 0 or stride == 0) return;
        const total = n_pairs * stride;
        // deinterleave.comp indexes by gl_GlobalInvocationID.x only and
        // takes no element offset; oversized inputs take the CPU kernel.
        if (total > max_elems_per_dispatch) {
            self.sync();
            var cpu = CpuBackend{};
            cpu.deinterleave(input, out_a, out_b, stride, n_pairs);
            return;
        }
        const sz = total * @sizeOf(f32);
        const in_buf = self.getInputBuf(input, sz * 2);
        const a_buf = self.getOutputBuf(out_a, sz);
        const b_buf = self.getOutputBuf(out_b, sz);
        const params = [2]u32{ @intCast(stride), @intCast(n_pairs) };
        const bufs = [_]VkBuf{ in_buf, a_buf, b_buf };
        const buf_sizes = [_]usize{ sz * 2, sz, sz };
        self.dispatch(self.pipe_deinterleave, &bufs, &buf_sizes, @ptrCast(&params), 8, @intCast(@divCeil(total, workgroup_size)));
    }

    /// Split concatenated Q+gate per-head data into separate arrays.
    pub fn splitQGate(self: *VulkanBackend, qg: [*]const f32, q_out: [*]f32, g_out: [*]f32, head_dim: usize, n_heads: usize) void {
        if (head_dim == 0 or n_heads == 0) return;
        const total = n_heads * head_dim;
        // split_qgate.comp indexes by gl_GlobalInvocationID.x only and
        // takes no element offset; oversized inputs take the CPU kernel.
        if (total > max_elems_per_dispatch) {
            self.sync();
            var cpu = CpuBackend{};
            cpu.splitQGate(qg, q_out, g_out, head_dim, n_heads);
            return;
        }
        const sz = total * @sizeOf(f32);
        const qg_buf = self.getInputBuf(qg, sz * 2);
        const q_buf = self.getOutputBuf(q_out, sz);
        const g_buf = self.getOutputBuf(g_out, sz);
        const params = [2]u32{ @intCast(head_dim), @intCast(n_heads) };
        const bufs = [_]VkBuf{ qg_buf, q_buf, g_buf };
        const buf_sizes = [_]usize{ sz * 2, sz, sz };
        self.dispatch(self.pipe_split_qgate, &bufs, &buf_sizes, @ptrCast(&params), 8, @intCast(@divCeil(total, workgroup_size)));
    }

    /// Batched GEMV, sequential dispatch on Vulkan.
    pub fn gemvMulti(self: *VulkanBackend, x: [*]const f32, ops: []const backend_mod.GemvOp, k: usize) void {
        for (ops) |op| {
            if (op.mlx_scales) |s| {
                self.gemvMlxQ(x, op.w.data, s, op.mlx_biases.?, op.y, op.n, k, op.mlx_bits, op.mlx_group_size);
            } else {
                self.gemv(x, op.w, op.y, op.n, k);
            }
        }
    }

    /// Allocate a KV cache slice, plain allocator on Vulkan.
    pub fn allocKvSlice(_: *VulkanBackend, allocator: std.mem.Allocator, n: usize) error{OutOfMemory}![]u8 {
        return allocator.alloc(u8, n);
    }

    /// Free a KV cache slice allocated via allocKvSlice.
    pub fn freeKvSlice(_: *VulkanBackend, allocator: std.mem.Allocator, slice: []u8) void {
        allocator.free(slice);
    }

    /// Vulkan cannot page-lock an arbitrary host pointer: importing existing
    /// host memory needs VK_EXT_external_memory_host, whose allocation must be
    /// imported as a VkDeviceMemory before use rather than registered in place.
    /// Uploads keep going through the driver's host-visible staging buffer.
    pub fn hostRegister(_: *VulkanBackend, _: [*]const u8, _: usize) bool {
        return false;
    }

    pub fn hostUnregister(_: *VulkanBackend, _: [*]const u8, _: usize) void {}

    /// Create Vulkan buffer wrapping RAM-tier KV block with zero copy.
    /// See `Backend.reserveActivation`. Now that descriptors carry an offset and
    /// `findContainingAct` resolves sub-ranges, this works the same way it does on
    /// the pointer-based backends: establish the parent, and every per-token
    /// lookup binds a slice of it.
    ///
    /// It is also why batched prefill is slower than one token at a time here.
    /// Measured on a 7900 XTX, Qwen2.5 1.5B: 2586 ms at chunk size 1, 5405 ms
    /// batched, and 2858 ms batched with these reserves stubbed out. So the whole
    /// range establishment is the cost, not the sub-range lookup (a one-entry memo
    /// over that lookup measured no change at all and was dropped). Stubbing them
    /// is not an option: without the parent, per-token slices upload from host and
    /// miss whatever the GPU wrote. Correct and slower wins, and the prefill chunk
    /// size defaults to 1 on this backend for that reason.
    pub fn reserveActivation(self: *VulkanBackend, ptr: *const anyopaque, bytes: usize, mode: backend_mod.Backend.ActReserve) void {
        if (bytes == 0) return;
        _ = switch (mode) {
            .read => self.getInputBuf(@as([*]const u8, @ptrCast(ptr)), bytes),
            .write => self.getOutputBuf(@as([*]const u8, @ptrCast(ptr)), bytes),
            .read_write => self.getInPlaceBuf(@as([*]const u8, @ptrCast(ptr)), bytes),
        };
    }

    // ── Batched prefill ops (loop-of-single fallback) ──────────

    /// GEMM: Y[n_tok × n_out] = X[n_tok × n_in] @ W[n_out × n_in]^T.
    /// Sequential loop-of-GEMV fallback, no native Vulkan GEMM kernel yet.
    pub fn gemm(self: *VulkanBackend, x: [*]const f32, w: TensorData, y: [*]f32, n_tok: usize, n_out: usize, n_in: usize) void {
        // Reserve both ranges whole before the per-token loop; see
        // `Backend.reserveActivation` for why a loop of sub-range ops otherwise
        // leaves device state a later whole-range op cannot see.
        self.reserveActivation(x, n_tok * n_in * @sizeOf(f32), .read);
        self.reserveActivation(y, n_tok * n_out * @sizeOf(f32), .write);
        for (0..n_tok) |t| self.gemv(x + t * n_in, w, y + t * n_out, n_out, n_in);
    }

    /// Batched RMS normalization, each of n_tok rows normalized independently.
    pub fn rmsNormBatched(self: *VulkanBackend, input: [*]const f32, weight: [*]const f32, output: [*]f32, n_tok: usize, dim: usize, eps: f32) void {
        self.reserveActivation(input, n_tok * dim * @sizeOf(f32), .read);
        self.reserveActivation(output, n_tok * dim * @sizeOf(f32), .write);
        for (0..n_tok) |t| self.rmsNorm(input + t * dim, weight, output + t * dim, dim, eps);
    }

    /// Batched RoPE, each of n_tok vectors at positions[0..n_tok].
    pub fn ropeBatched(self: *VulkanBackend, x: [*]f32, positions: [*]const u32, n_tok: usize, n_heads: usize, head_dim: usize, rope_dim: usize, theta: f32) void {
        const stride = n_heads * head_dim;
        self.reserveActivation(x, n_tok * stride * @sizeOf(f32), .read_write);
        for (0..n_tok) |t| self.rope(x + t * stride, positions[t], n_heads, head_dim, rope_dim, theta);
    }

    /// Tree-structured scaled dot-product attention for speculative decoding verification.
    pub fn sdpaTree(self: *VulkanBackend, q_all: [*]const f32, prefix_keys: [*]const u8, prefix_values: [*]const u8, tree_keys: [*]const f32, tree_values: [*]const f32, output: [*]f32, ancestor_masks: [*]const [8]u64, nh: usize, nkv: usize, hd: usize, prefix_len: usize, n_nodes: u32, scale: f32, kv_type_k: KvQuantType, kv_type_v: KvQuantType) void {
        if (kv_type_k.discreteGpuUsesCpuSdpa() or kv_type_v.discreteGpuUsesCpuSdpa()) {
            self.sync();
            var cpu = CpuBackend{};
            cpu.sdpaTree(q_all, prefix_keys, prefix_values, tree_keys, tree_values, output, ancestor_masks, nh, nkv, hd, prefix_len, n_nodes, scale, kv_type_k, kv_type_v);
            return;
        }
        if (kv_type_k == .f32 and kv_type_v == .f32 and n_nodes > 0) {
            const kvd = nkv * hd;
            const q_sz = n_nodes * nh * hd * @sizeOf(f32);
            const kv_sz = prefix_len * kvd * @sizeOf(f32);
            const tk_sz = n_nodes * kvd * @sizeOf(f32);
            const mask_sz = n_nodes * 8 * @sizeOf(u64);
            self.syncHostRanges(&.{
                HostRange.of(q_all, q_sz),      HostRange.of(prefix_keys, kv_sz), HostRange.of(prefix_values, kv_sz),
                HostRange.of(tree_keys, tk_sz), HostRange.of(tree_values, tk_sz), HostRange.of(ancestor_masks, mask_sz),
            }, &.{HostRange.of(output, q_sz)});
            const q_pool = self.getPooledBuf(q_sz);
            defer self.releasePooledBuf(q_pool);
            const pk_pool = self.getPooledBuf(kv_sz);
            defer self.releasePooledBuf(pk_pool);
            const pv_pool = self.getPooledBuf(kv_sz);
            defer self.releasePooledBuf(pv_pool);
            const tk_pool = self.getPooledBuf(tk_sz);
            defer self.releasePooledBuf(tk_pool);
            const tv_pool = self.getPooledBuf(tk_sz);
            defer self.releasePooledBuf(tv_pool);
            const o_pool = self.getPooledBuf(q_sz);
            defer self.releasePooledBuf(o_pool);
            const m_pool = self.getPooledBuf(mask_sz);
            defer self.releasePooledBuf(m_pool);
            self.uploadBuffer(q_pool.mem, @ptrCast(q_all), q_sz);
            self.uploadBuffer(pk_pool.mem, @ptrCast(prefix_keys), kv_sz);
            self.uploadBuffer(pv_pool.mem, @ptrCast(prefix_values), kv_sz);
            self.uploadBuffer(tk_pool.mem, @ptrCast(tree_keys), tk_sz);
            self.uploadBuffer(tv_pool.mem, @ptrCast(tree_values), tk_sz);
            self.uploadBuffer(m_pool.mem, @ptrCast(ancestor_masks), mask_sz);
            const Params = extern struct { nh_v: u32, nkv_v: u32, hd_v: u32, prefix_len_v: u32, n_nodes_v: u32, scale_v: f32 };
            const params = Params{ .nh_v = @intCast(nh), .nkv_v = @intCast(nkv), .hd_v = @intCast(hd), .prefix_len_v = @intCast(prefix_len), .n_nodes_v = n_nodes, .scale_v = scale };
            const bufs = [_]VkBuf{ q_pool, pk_pool, pv_pool, tk_pool, tv_pool, o_pool, m_pool };
            const sizes = [_]usize{ q_sz, kv_sz, kv_sz, tk_sz, tk_sz, q_sz, mask_sz };
            self.dispatch(self.pipe_sdpa_tree, &bufs, &sizes, @ptrCast(&params), @sizeOf(Params), @intCast(n_nodes * nh));
            self.downloadF32(o_pool.mem, output, n_nodes * nh * hd);
            return;
        }
        @panic("Vulkan sdpaTree: unsupported KV type (need f32); use --kv-type f32 or --backend cpu");
    }

    /// Prefill SDPA, sequential loop over tokens, calling single-token sdpa.
    pub fn sdpaPrefill(self: *VulkanBackend, q: [*]const f32, k: [*]const f32, v: [*]const f32, kv_keys: []u8, kv_values: []u8, output: [*]f32, nh: usize, nkv: usize, hd: usize, prev_len: usize, n_tok: usize, scale: f32, kv_type_k: KvQuantType, kv_type_v: KvQuantType) void {
        const kvd = nkv * hd;
        self.reserveActivation(q, n_tok * nh * hd * @sizeOf(f32), .read);
        self.reserveActivation(k, n_tok * kvd * @sizeOf(f32), .read);
        self.reserveActivation(v, n_tok * kvd * @sizeOf(f32), .read);
        self.reserveActivation(output, n_tok * nh * hd * @sizeOf(f32), .write);
        for (0..n_tok) |t| {
            self.sdpa(q + t * nh * hd, kv_keys, kv_values, k + t * kvd, v + t * kvd, output + t * nh * hd, nh, nkv, hd, prev_len + t, scale, kv_type_k, kv_type_v);
        }
    }

    /// DeltaNet SSM recurrence.
    pub fn deltaNet(self: *VulkanBackend, conv_in: [*]const f32, conv_out: [*]f32, z_buf: [*]const f32, alpha_buf: [*]const f32, beta_buf: [*]const f32, output: [*]f32, conv_state: [*]f32, ssm_state: []f32, ssm_a: [*]const f32, dt_bias: [*]const f32, conv_w: [*]const f32, ssm_norm_w: [*]const f32, p: backend_mod.DeltaNetParams) void {
        const num_v = p.num_v_heads;
        const num_k = p.num_k_heads;
        const hkd = p.head_k_dim;
        const hvd = p.head_v_dim;

        self.sync();
        if (num_v > max_deltanet_v_heads) @panic("Vulkan deltaNet: num_v_heads exceeds max_deltanet_v_heads");
        var gate_arr: [max_deltanet_v_heads]f32 = undefined;
        var beta_arr: [max_deltanet_v_heads]f32 = undefined;
        for (0..num_v) |h| {
            gate_arr[h] = ssm_a[h] * math_ops.softplus(alpha_buf[h] + dt_bias[h]);
            beta_arr[h] = math_ops.sigmoid(beta_buf[h]);
        }

        self.causalConv1dSilu(conv_out, conv_state, conv_in, conv_w, null, p.conv_ch, p.d_conv);
        self.sync();

        const q_off: usize = if (p.kqv_order) num_k * hkd else 0;
        const k_off: usize = if (p.kqv_order) 0 else num_k * hkd;
        for (0..num_k) |h| {
            self.l2Norm(conv_out + q_off + h * hkd, hkd, p.rms_eps);
            self.l2Norm(conv_out + k_off + h * hkd, hkd, p.rms_eps);
        }
        self.sync();

        const q_ptr = conv_out + q_off;
        const k_ptr = conv_out + k_off;
        const v_off: usize = 2 * num_k * hkd;
        const v_ptr = conv_out + v_off;

        const q_sz = num_k * hkd * @sizeOf(f32);
        const v_sz = num_v * hvd * @sizeOf(f32);
        const gate_sz = num_v * @sizeOf(f32);
        const state_sz = ssm_state.len * @sizeOf(f32);
        const norm_sz = hvd * @sizeOf(f32);

        const q_pool = self.getPooledBuf(q_sz);
        defer self.releasePooledBuf(q_pool);
        const k_pool = self.getPooledBuf(q_sz);
        defer self.releasePooledBuf(k_pool);
        const v_pool = self.getPooledBuf(v_sz);
        defer self.releasePooledBuf(v_pool);
        const gate_pool = self.getPooledBuf(gate_sz);
        defer self.releasePooledBuf(gate_pool);
        const beta_pool = self.getPooledBuf(gate_sz);
        defer self.releasePooledBuf(beta_pool);
        const z_pool = self.getPooledBuf(v_sz);
        defer self.releasePooledBuf(z_pool);
        const norm_vk = self.getOrUpload(@ptrCast(ssm_norm_w), norm_sz);
        const state_pool = self.getPooledBuf(state_sz);
        defer self.releasePooledBuf(state_pool);
        const out_buf = self.getPooledBuf(v_sz);
        defer self.releasePooledBuf(out_buf);

        self.uploadBuffer(q_pool.mem, @ptrCast(q_ptr), q_sz);
        self.uploadBuffer(k_pool.mem, @ptrCast(k_ptr), q_sz);
        self.uploadBuffer(v_pool.mem, @ptrCast(v_ptr), v_sz);
        self.uploadBuffer(gate_pool.mem, @ptrCast(&gate_arr), gate_sz);
        self.uploadBuffer(beta_pool.mem, @ptrCast(&beta_arr), gate_sz);
        self.uploadBuffer(z_pool.mem, @ptrCast(z_buf), v_sz);
        self.uploadBuffer(state_pool.mem, @ptrCast(ssm_state.ptr), state_sz);

        const Params = extern struct { nvh: u32, nkh: u32, hkd_v: u32, hvd_v: u32, q_scale: f32, rms_eps: f32, k_head_tiled: u32, out_gate_sigmoid: u32 };
        const params = Params{ .nvh = @intCast(num_v), .nkh = @intCast(num_k), .hkd_v = @intCast(hkd), .hvd_v = @intCast(hvd), .q_scale = p.q_scale, .rms_eps = p.rms_eps, .k_head_tiled = @intFromBool(p.k_head_tiled), .out_gate_sigmoid = @intFromBool(p.out_gate_sigmoid) };
        const bufs = [_]VkBuf{ q_pool, k_pool, v_pool, gate_pool, beta_pool, z_pool, norm_vk, state_pool, out_buf };
        const sizes = [_]usize{ q_sz, q_sz, v_sz, gate_sz, gate_sz, v_sz, norm_sz, state_sz, v_sz };
        self.dispatch(self.pipe_deltanet, &bufs, &sizes, @ptrCast(&params), @sizeOf(Params), @intCast(num_v));
        self.downloadF32(out_buf.mem, output, num_v * hvd);
        self.downloadF32(state_pool.mem, @ptrCast(ssm_state.ptr), ssm_state.len);
    }

    /// Submit all pending dispatches and download dirty activations to host.
    /// Whether `gemv` has a kernel for `dt`. False exactly for the codebook
    /// dtypes its dispatch panics on; a model routes those to the CPU.
    pub fn hasGemvKernel(_: *const VulkanBackend, dt: backend_mod.DType) bool {
        return switch (dt) {
            .iq2_xxs, .iq2_xs, .iq2_s, .iq3_xxs, .iq3_s, .iq1_s, .iq1_m => false,
            else => true,
        };
    }

    pub fn sync(self: *VulkanBackend) void {
        self.flushActivations();
    }
    /// Marks the start of a batch of dispatches (no-op for Vulkan).
    pub fn beginBatch(_: *VulkanBackend) void {}
    /// Marks the end of a batch of dispatches (no-op for Vulkan).
    pub fn endBatch(_: *VulkanBackend) void {}

    /// Returns backend startup information for display.
    pub fn backendInfo(self: *const VulkanBackend) backend_mod.BackendInfo {
        return .{
            .name = "Vulkan",
            .device_name = self.device_name[0..self.device_name_len],
            .lib_name = vk_lib_name,
            .n_gpu_kernels = n_pipelines,
            .kernel_type = "SPIR-V",
            .total_mem = self.total_vram,
            .driver_version = std.mem.sliceTo(&self.vk_ver_str, 0),
        };
    }

    // ── TurboQuant helpers ────────────────────────────────────

    /// Fused Scaled Dot-Product Attention.
    /// One workgroup per query head. Supports f32 and TurboQuant 2/3/4-bit KV cache.
    /// TurboQuant dequantization happens in-GPU via the sdpa_turbo shader.
    /// KV append for turbo types uses CPU quantization (once per token per layer).
    /// q8_0 and nvfp4_ds_mla use CPU SDPA (no Vulkan shader for those layouts).
    pub fn sdpa(self: *VulkanBackend, q: [*]const f32, keys: []u8, values: []u8, k_new: [*]const f32, v_new: [*]const f32, output: [*]f32, nh: usize, nkv: usize, hd: usize, seq_len: usize, scale: f32, kv_type_k: backend_mod.KvQuantType, kv_type_v: backend_mod.KvQuantType) void {
        const is_turbo_k = kv_type_k.isTurbo();
        const is_turbo_v = kv_type_v.isTurbo();
        const is_f32_k = (kv_type_k == .f32);
        const is_f32_v = (kv_type_v == .f32);

        // nvfp4_ds_mla: no Vulkan SDPA shader. DS4 MLA decode already uses CPU
        // kvDot for compressed attention; uncompressed SDPA matches that path.
        if (kv_type_k.discreteGpuUsesCpuSdpa() or kv_type_v.discreteGpuUsesCpuSdpa()) {
            self.sync();
            var cpu = CpuBackend{};
            cpu.sdpa(q, keys, values, k_new, v_new, output, nh, nkv, hd, seq_len, scale, kv_type_k, kv_type_v);
            return;
        }

        // Non-turbo, non-f32 quantized KV: no GPU kernel yet
        if ((!is_f32_k and !is_turbo_k) or (!is_f32_v and !is_turbo_v)) {
            @panic("Vulkan SDPA: unsupported KV type, use --kv-type f32 or turbo2/3/4");
        }

        const kvd = nkv * hd;
        const sl = seq_len + 1;

        if (sl > sdpa_max_seq_len or hd > sdpa_max_head_dim) @panic("Vulkan SDPA: sequence or head dim exceeds GPU limit, reduce --ctx-size");

        // Flush pending GPU work so k_new/v_new host data is readable
        self.flushActivations();

        if (is_f32_k and is_f32_v) {
            // Pure f32 path: CPU append to host KV cache, then GPU SDPA
            const f32_keys: []f32 = @as([*]f32, @ptrCast(@alignCast(keys.ptr)))[0 .. keys.len / @sizeOf(f32)];
            const f32_values: []f32 = @as([*]f32, @ptrCast(@alignCast(values.ptr)))[0 .. values.len / @sizeOf(f32)];
            @memcpy(f32_keys[seq_len * kvd ..][0..kvd], k_new[0..kvd]);
            @memcpy(f32_values[seq_len * kvd ..][0..kvd], v_new[0..kvd]);

            const q_sz = nh * hd * @sizeOf(f32);
            const k_sz = sl * kvd * @sizeOf(f32);
            const v_sz = sl * kvd * @sizeOf(f32);
            const o_sz = nh * hd * @sizeOf(f32);

            // Use activation cache for Q and output; upload KV directly (grows each token)
            const q_buf = self.getInputBuf(q, q_sz);
            const o_buf = self.getOutputBuf(output, o_sz);

            // KV cache: upload the used portion (sl tokens, not full allocation)
            const k_buf = self.getPooledBuf(k_sz);
            defer self.releasePooledBuf(k_buf);
            const v_buf = self.getPooledBuf(v_sz);
            defer self.releasePooledBuf(v_buf);
            self.uploadBuffer(k_buf.mem, @ptrCast(f32_keys.ptr), k_sz);
            self.uploadBuffer(v_buf.mem, @ptrCast(f32_values.ptr), v_sz);

            const params = extern struct { nh_v: u32, nkv_v: u32, hd_v: u32, sl_v: u32, scale_v: f32 }{
                .nh_v = @intCast(nh),
                .nkv_v = @intCast(nkv),
                .hd_v = @intCast(hd),
                .sl_v = @intCast(sl),
                .scale_v = scale,
            };
            const bufs = [_]VkBuf{ q_buf, k_buf, v_buf, o_buf };
            const sizes = [_]usize{ q_sz, k_sz, v_sz, o_sz };
            self.dispatch(self.pipe_sdpa, &bufs, &sizes, @ptrCast(&params), 20, @intCast(nh));
        } else {
            // Turbo or mixed path: CPU quantization for KV append (once per token,
            // not the SDPA hot path), then GPU turbo SDPA.
            const k_off = kv_quant.kvByteOffset(kv_type_k, seq_len * kvd);
            const v_off = kv_quant.kvByteOffset(kv_type_v, seq_len * kvd);
            kv_quant.kvStore(keys.ptr + k_off, k_new, kvd, kv_type_k);
            kv_quant.kvStore(values.ptr + v_off, v_new, kvd, kv_type_v);

            const k_cache_bytes = kv_quant.kvSliceBytes(kv_type_k, sl * kvd);
            const v_cache_bytes = kv_quant.kvSliceBytes(kv_type_v, sl * kvd);
            const q_sz = nh * hd * @sizeOf(f32);
            const o_sz = nh * hd * @sizeOf(f32);

            const q_buf = self.getPooledBuf(q_sz);
            defer self.releasePooledBuf(q_buf);
            const k_buf = self.getPooledBuf(k_cache_bytes);
            defer self.releasePooledBuf(k_buf);
            const v_buf = self.getPooledBuf(v_cache_bytes);
            defer self.releasePooledBuf(v_buf);
            const o_buf = self.getPooledBuf(o_sz);
            defer self.releasePooledBuf(o_buf);

            self.uploadBuffer(q_buf.mem, @ptrCast(q), q_sz);
            self.uploadBuffer(k_buf.mem, @ptrCast(keys.ptr), k_cache_bytes);
            self.uploadBuffer(v_buf.mem, @ptrCast(values.ptr), v_cache_bytes);

            const params = extern struct {
                nh_v: u32,
                nkv_v: u32,
                hd_v: u32,
                sl_v: u32,
                scale_v: f32,
                bits_k_v: u32,
                bits_v_v: u32,
                block_bytes_k_v: u32,
                block_bytes_v_v: u32,
            }{
                .nh_v = @intCast(nh),
                .nkv_v = @intCast(nkv),
                .hd_v = @intCast(hd),
                .sl_v = @intCast(sl),
                .scale_v = scale,
                .bits_k_v = kv_type_k.turboBits(),
                .bits_v_v = kv_type_v.turboBits(),
                .block_bytes_k_v = kv_type_k.turboBlockByteSize(),
                .block_bytes_v_v = kv_type_v.turboBlockByteSize(),
            };
            const bufs = [_]VkBuf{ q_buf, k_buf, v_buf, o_buf };
            const sizes = [_]usize{ q_sz, k_cache_bytes, v_cache_bytes, o_sz };
            self.dispatch(self.pipe_sdpa_turbo, &bufs, &sizes, @ptrCast(&params), 36, @intCast(nh));
            self.downloadF32(o_buf.mem, output, nh * hd);
        }
    }

    /// Paged SDPA: block-table-indexed attention for non-contiguous KV cache.
    /// Appends k_new/v_new to paged cache, gathers blocks into flat contiguous
    /// buffers, uploads to GPU, then dispatches the paged SDPA SPIR-V kernel.
    /// f32 KV only (paged cache stores f32).
    pub fn sdpaPaged(self: *VulkanBackend, q: [*]const f32, kv_view: PagedKvView, k_new: [*]const f32, v_new: [*]const f32, output: [*]f32, nh: usize, nkv: usize, hd: usize, scale: f32, _: KvQuantType, _: KvQuantType) void {
        const kvd = nkv * hd;
        const sl = kv_view.seq_len + 1;

        if (sl > sdpa_max_seq_len or hd > sdpa_max_head_dim)
            @panic("Vulkan sdpaPaged: sequence or head dim exceeds GPU limit, reduce --ctx-size");

        // Flush pending GPU work so CPU can read k_new/v_new
        self.flushActivations();

        // Append k_new/v_new at current seq_len position
        @memcpy(kv_view.keyPtrMut(kv_view.seq_len)[0..kvd], k_new[0..kvd]);
        @memcpy(kv_view.valuePtrMut(kv_view.seq_len)[0..kvd], v_new[0..kvd]);

        // Gather scattered blocks into flat contiguous buffers.
        const n_logical_blocks = (std.math.add(usize, sl, @as(usize, kv_view.block_size) - 1) catch @panic("Vulkan sdpaPaged: size overflows usize")) / @as(usize, kv_view.block_size);
        var max_phys: u32 = 0;
        for (kv_view.block_table[0..n_logical_blocks]) |phys_id| max_phys = @max(max_phys, phys_id);
        const n_phys_blocks: usize = std.math.add(usize, @as(usize, max_phys), 1) catch @panic("Vulkan sdpaPaged: size overflows usize");
        const block_stride = std.math.mul(usize, @as(usize, kv_view.block_size), kvd) catch @panic("Vulkan sdpaPaged: size overflows usize");
        const flat_elems = std.math.mul(usize, n_phys_blocks, block_stride) catch @panic("Vulkan sdpaPaged: size overflows usize");
        const flat_bytes = std.math.mul(usize, flat_elems, @sizeOf(f32)) catch @panic("Vulkan sdpaPaged: size overflows usize");

        // Reuse persistent staging buffers (grow 2x as needed, never shrink)
        if (self.sdpa_flat_keys == null or self.sdpa_flat_keys.?.len < flat_elems) {
            const doubled = if (self.sdpa_flat_keys) |old| std.math.mul(usize, old.len, 2) catch flat_elems else flat_elems;
            const new_cap = @max(flat_elems, doubled);
            const new_buf = self.allocator.alloc(f32, new_cap) catch @panic("Vulkan sdpaPaged: out of memory for flat key staging buffer");
            if (self.sdpa_flat_keys) |old| self.allocator.free(old);
            self.sdpa_flat_keys = new_buf;
        }
        if (self.sdpa_flat_vals == null or self.sdpa_flat_vals.?.len < flat_elems) {
            const doubled_v = if (self.sdpa_flat_vals) |old| std.math.mul(usize, old.len, 2) catch flat_elems else flat_elems;
            const new_cap_v = @max(flat_elems, doubled_v);
            const new_buf_v = self.allocator.alloc(f32, new_cap_v) catch @panic("Vulkan sdpaPaged: out of memory for flat value staging buffer");
            if (self.sdpa_flat_vals) |old| self.allocator.free(old);
            self.sdpa_flat_vals = new_buf_v;
        }
        const flat_keys = self.sdpa_flat_keys.?;
        const flat_vals = self.sdpa_flat_vals.?;

        for (kv_view.block_table[0..n_logical_blocks]) |phys_id| {
            const dst_off = @as(usize, phys_id) * block_stride;
            const blk = kv_view.blocks[phys_id];
            @memcpy(flat_keys[dst_off..][0..block_stride], blk.keys[0..block_stride]);
            @memcpy(flat_vals[dst_off..][0..block_stride], blk.values[0..block_stride]);
        }

        // GPU dispatch
        const q_sz = nh * hd * @sizeOf(f32);
        const bt_sz = n_logical_blocks * @sizeOf(u32);
        const o_sz = nh * hd * @sizeOf(f32);

        const q_buf = self.getInputBuf(q, q_sz);
        const o_buf = self.getOutputBuf(output, o_sz);
        const k_buf = self.getPooledBuf(flat_bytes);
        defer self.releasePooledBuf(k_buf);
        const v_buf = self.getPooledBuf(flat_bytes);
        defer self.releasePooledBuf(v_buf);
        const bt_buf = self.getPooledBuf(bt_sz);
        defer self.releasePooledBuf(bt_buf);

        self.uploadBuffer(k_buf.mem, @ptrCast(flat_keys.ptr), flat_bytes);
        self.uploadBuffer(v_buf.mem, @ptrCast(flat_vals.ptr), flat_bytes);
        self.uploadBuffer(bt_buf.mem, @ptrCast(kv_view.block_table.ptr), bt_sz);

        const params = extern struct { nh_v: u32, nkv_v: u32, hd_v: u32, sl_v: u32, scale_v: f32, paged_bs_v: u32 }{
            .nh_v = @intCast(nh),
            .nkv_v = @intCast(nkv),
            .hd_v = @intCast(hd),
            .sl_v = @intCast(sl),
            .scale_v = scale,
            .paged_bs_v = kv_view.block_size,
        };
        const bufs = [_]VkBuf{ q_buf, k_buf, v_buf, o_buf, bt_buf };
        const sizes = [_]usize{ q_sz, flat_bytes, flat_bytes, o_sz, bt_sz };
        self.dispatch(self.pipe_sdpa_paged, &bufs, &sizes, @ptrCast(&params), 24, @intCast(nh));
    }

    /// SDPA with per-head softmax stats for split-attention merge.
    /// Fills identity stats (max=0, sum=1), GPU SDPA already produces
    /// normalized output, so the merge formula treats it as-is.
    pub fn sdpaWithStats(self: *VulkanBackend, q: [*]const f32, keys: []u8, values: []u8, k_new: [*]const f32, v_new: [*]const f32, output: [*]f32, head_max: [*]f32, head_sum: [*]f32, nh: usize, nkv: usize, hd: usize, seq_len: usize, scale: f32, kv_type_k: KvQuantType, kv_type_v: KvQuantType) void {
        // No stats-reporting kernel here yet. Running the normal SDPA and
        // writing identity stats (max=0, sum=1) would not be "no stats": a
        // merge weights the partials by them, so the identity silently
        // reweights both sides. The cpu path reports real ones.
        self.sync();
        // No thread pool on this backend; the cpu kernel runs single
        // threaded, which is acceptable for a path that only triggers on a
        // tiered cache this backend does not support anyway.
        var cpu = CpuBackend{};
        cpu.sdpaWithStats(q, keys, values, k_new, v_new, output, head_max, head_sum, nh, nkv, hd, seq_len, scale, kv_type_k, kv_type_v);
    }
};

// ── Tests ─────────────────────────────────────────────────────────

test "VulkanBackend init and silu" {
    var vk_be = VulkanBackend.init(std.testing.allocator, 0) catch |err| {
        if (err == error.VulkanNotAvailable or err == error.VulkanInitFailed or err == error.NoVulkanDevice) return error.SkipZigTest;
        return err;
    };
    defer vk_be.deinit();

    var input = [_]f32{ 0.0, 1.0, -1.0, 2.0 };
    var output: [4]f32 = undefined;
    vk_be.silu(&input, &output, 4);
    // Deferred dispatch: results reach host memory only after sync.
    vk_be.sync();
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), output[0], 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 0.7311), output[1], 0.01);
    try std.testing.expectApproxEqAbs(@as(f32, -0.2689), output[2], 0.01);
    try std.testing.expectApproxEqAbs(@as(f32, 1.7616), output[3], 0.01);
}

test "VulkanBackend gelu" {
    var vk_be = VulkanBackend.init(std.testing.allocator, 0) catch |err| {
        if (err == error.VulkanNotAvailable or err == error.VulkanInitFailed or err == error.NoVulkanDevice) return error.SkipZigTest;
        return err;
    };
    defer vk_be.deinit();

    var input = [_]f32{ 0.0, 1.0, -1.0, 2.0 };
    var output: [4]f32 = undefined;
    vk_be.gelu(&input, &output, 4);
    // GELU(0) = 0, GELU(1) ≈ 0.841, GELU(-1) ≈ -0.159, GELU(2) ≈ 1.955
    vk_be.sync();
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), output[0], 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 0.841), output[1], 0.01);
    try std.testing.expectApproxEqAbs(@as(f32, -0.159), output[2], 0.01);
    try std.testing.expectApproxEqAbs(@as(f32, 1.955), output[3], 0.01);
}

test "VulkanBackend rmsNorm" {
    var vk_be = VulkanBackend.init(std.testing.allocator, 0) catch |err| {
        if (err == error.VulkanNotAvailable or err == error.VulkanInitFailed or err == error.NoVulkanDevice) return error.SkipZigTest;
        return err;
    };
    defer vk_be.deinit();

    var input = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    var weight = [_]f32{ 1.0, 2.0, 0.5, 3.0 };
    var output: [4]f32 = undefined;
    vk_be.rmsNorm(&input, &weight, &output, 4, 1e-6);
    // RMS = sqrt((1+4+9+16)/4) = sqrt(7.5) ≈ 2.7386
    // output[i] = input[i] * weight[i] / RMS
    vk_be.sync();
    try std.testing.expectApproxEqAbs(@as(f32, 0.3651), output[0], 0.01);
    try std.testing.expectApproxEqAbs(@as(f32, 1.4606), output[1], 0.01);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5477), output[2], 0.01);
    try std.testing.expectApproxEqAbs(@as(f32, 4.3818), output[3], 0.01);
}

test "VulkanBackend elementwise ops are no-ops on empty input" {
    // Uninitialized backend: guards must return before any GPU call.
    var be = VulkanBackend{};
    var buf: [4]f32 = .{ 1, 2, 3, 4 };
    be.silu(&buf, &buf, 0);
    be.gelu(&buf, &buf, 0);
    be.add(&buf, &buf, &buf, 0);
    be.mul(&buf, &buf, &buf, 0);
    be.softmax(&buf, 0);
    be.rmsNorm(&buf, &buf, &buf, 0, 1e-6);
    be.l2Norm(&buf, 0, 1e-6);
    be.sigmoidMul(&buf, &buf, 0);
    be.siluMul(&buf, &buf, &buf, 0);
    be.geluMul(&buf, &buf, &buf, 0);
    be.addScaled(&buf, &buf, 1.0, 0);
    be.rmsNormAdd(&buf, &buf, &buf, 0, 1e-6);
    be.addRmsNorm(&buf, &buf, &buf, &buf, 0, 1e-6);
    be.rmsNormMulti(&buf, &buf, 0, 4, 1e-6);
    be.rmsNormMulti(&buf, &buf, 2, 0, 1e-6);
    be.deinterleave(&buf, &buf, &buf, 0, 2);
    be.deinterleave(&buf, &buf, &buf, 2, 0);
    be.splitQGate(&buf, &buf, &buf, 0, 2);
    be.rope(&buf, 0, 0, 4, 4, 10000.0);
    be.rope(&buf, 0, 2, 4, 0, 10000.0);
    try std.testing.expectEqual([_]f32{ 1, 2, 3, 4 }, buf);
}

test "VulkanBackend softmax" {
    var vk_be = VulkanBackend.init(std.testing.allocator, 0) catch |err| {
        if (err == error.VulkanNotAvailable or err == error.VulkanInitFailed or err == error.NoVulkanDevice) return error.SkipZigTest;
        return err;
    };
    defer vk_be.deinit();

    var data = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    vk_be.softmax(&data, 4);
    // softmax([1,2,3,4]) ≈ [0.0321, 0.0871, 0.2369, 0.6439]
    vk_be.sync();
    var sum: f32 = 0;
    for (&data) |v| sum += v;
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), sum, 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0321), data[0], 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0871), data[1], 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, 0.2369), data[2], 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, 0.6439), data[3], 1e-3);
}

test "VulkanBackend l2Norm" {
    var vk_be = VulkanBackend.init(std.testing.allocator, 0) catch |err| {
        if (err == error.VulkanNotAvailable or err == error.VulkanInitFailed or err == error.NoVulkanDevice) return error.SkipZigTest;
        return err;
    };
    defer vk_be.deinit();

    var data = [_]f32{ 3.0, 4.0, 0.0, 0.0 };
    vk_be.l2Norm(&data, 4, 1e-6);
    // L2 = 5, normalized: [0.6, 0.8, 0, 0]
    vk_be.sync();
    try std.testing.expectApproxEqAbs(@as(f32, 0.6), data[0], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 0.8), data[1], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), data[2], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), data[3], 1e-4);
}

test "Vulkan tuning constants are valid" {
    const testing = std.testing;

    try testing.expect(workgroup_size > 0);
    try testing.expect(workgroup_size <= 1024);
    try testing.expect(workgroup_size & (workgroup_size - 1) == 0);

    try testing.expect(max_physical_devices > 0);
    try testing.expect(max_queue_families > 0);
    try testing.expect(max_descriptor_sets > 0);
    try testing.expect(max_descriptors >= max_descriptor_sets);

    try testing.expect(sdpa_max_seq_len >= 1024);
    try testing.expect(sdpa_max_head_dim >= 64);
    try testing.expectEqual(@as(u32, 65535), max_workgroups_per_dim);
    try testing.expectEqual(@as(usize, 65535 * 256), max_elems_per_dispatch);
    try testing.expectEqual(@as(usize, 0), chunkCount(0));
    try testing.expectEqual(@as(usize, 1), chunkCount(max_elems_per_dispatch));
    try testing.expectEqual(@as(usize, 2), chunkCount(max_elems_per_dispatch + 1));
    try testing.expectEqual(@as(u32, 16), mxfp4_push_bytes);
    try testing.expectEqual(@as(u32, 8), mxfp4_min_group_size);
    try testing.expectEqual(builtin.target.os.tag != .macos, persist_pipeline_cache);
}

test "Vulkan pipeline binding counts" {
    // Verify the binding counts passed to createPipeline are consistent
    // Elementwise: 2 bufs, 4 bytes push
    // Binary: 3 bufs, 4 bytes push
    // GEMV: 3 bufs, 8 bytes push
    // NVFP4: 4 bufs, 8 bytes push
    // MLX: 5 bufs, 8 bytes push
    // GPTQ/AWQ: 5 bufs, 12 bytes push
    // SDPA: 4 bufs, 20 bytes push
    // SDPA turbo: 4 bufs, 36 bytes push
    // These are validated by successful init(), but we can verify the constants make sense.
    const testing = std.testing;

    // Push constant sizes must be multiples of 4 (GLSL std430 alignment)
    try testing.expectEqual(@as(u32, 16), mxfp4_push_bytes);
    try testing.expectEqual(@as(u32, 8), mxfp4_min_group_size);
    try testing.expectEqual(@as(u32, 0), mxfp4_scale_e4m3);
    try testing.expectEqual(@as(u32, 1), mxfp4_scale_e8m0);
    const push_sizes = [_]u32{ 4, 8, 12, 16, 20, 24, 36 };
    for (push_sizes) |sz| {
        try testing.expect(sz % 4 == 0);
        try testing.expect(sz <= 128); // Vulkan guarantees at least 128 bytes push constants
    }
}

test "Vulkan VK_API_VERSION_1_1 encoding" {
    const testing = std.testing;
    // VK_MAKE_API_VERSION(0, 1, 1, 0) = (0 << 29) | (1 << 22) | (1 << 12) | 0
    const major = (VK_API_VERSION_1_1 >> 22) & 0x7F;
    const minor = (VK_API_VERSION_1_1 >> 12) & 0x3FF;
    try testing.expectEqual(@as(u32, 1), major);
    try testing.expectEqual(@as(u32, 1), minor);
}

test "vkCachePath follows config.cacheDir layout" {
    // Base layout is pinned in config.test.formatCacheDir; the suffix and
    // the env-driven composition stay pinned here.
    var buf: [512]u8 = undefined;
    var cache_buf: [256]u8 = undefined;
    const base = config.cacheDir(&cache_buf) orelse {
        try std.testing.expect(vkCachePath(&buf) == null);
        return;
    };
    var want_buf: [512]u8 = undefined;
    try std.testing.expectEqualStrings(
        try std.mem.print(&want_buf, "{s}/agave/vk_pipeline_cache.bin", .{base}),
        vkCachePath(&buf).?,
    );
    try std.testing.expect(std.mem.find(u8, vkCachePath(&buf).?, "//") == null);
}

test "Vulkan n_pipelines and lib_name" {
    try std.testing.expectEqual(@as(u32, 49), VulkanBackend.n_pipelines);
    const expected_lib = switch (builtin.target.os.tag) {
        .macos => "libvulkan.1.dylib",
        .linux => "libvulkan.so.1",
        .windows => "vulkan-1.dll",
        else => "libvulkan.so",
    };
    try std.testing.expectEqualStrings(expected_lib, VulkanBackend.lib_name);
}

test "Vulkan backend public function signatures compile" {
    comptime {
        _ = @TypeOf(VulkanBackend.gemv);
        _ = @TypeOf(VulkanBackend.gemvMulti);
        _ = @TypeOf(VulkanBackend.gemvT);
        _ = @TypeOf(VulkanBackend.gemvNvfp4St);
        _ = @TypeOf(VulkanBackend.gemvMlxQ);
        _ = @TypeOf(VulkanBackend.gemvMxfp4St);
        _ = @TypeOf(VulkanBackend.gemvGptq);
        _ = @TypeOf(VulkanBackend.gemvAwq);
        _ = @TypeOf(VulkanBackend.rmsNorm);
        _ = @TypeOf(VulkanBackend.rmsNormMulti);
        _ = @TypeOf(VulkanBackend.addRmsNorm);
        _ = @TypeOf(VulkanBackend.silu);
        _ = @TypeOf(VulkanBackend.gelu);
        _ = @TypeOf(VulkanBackend.siluMul);
        _ = @TypeOf(VulkanBackend.geluMul);
        _ = @TypeOf(VulkanBackend.sigmoidMul);
        _ = @TypeOf(VulkanBackend.add);
        _ = @TypeOf(VulkanBackend.addScaled);
        _ = @TypeOf(VulkanBackend.mul);
        _ = @TypeOf(VulkanBackend.softmax);
        _ = @TypeOf(VulkanBackend.rope);
        _ = @TypeOf(VulkanBackend.embLookup);
        _ = @TypeOf(VulkanBackend.l2Norm);
        _ = @TypeOf(VulkanBackend.deinterleave);
        _ = @TypeOf(VulkanBackend.splitQGate);
        _ = @TypeOf(VulkanBackend.sdpa);
        _ = @TypeOf(VulkanBackend.sdpaPaged);
        _ = @TypeOf(VulkanBackend.sdpaWithStats);
        _ = @TypeOf(VulkanBackend.sdpaPrefill);
        _ = @TypeOf(VulkanBackend.sdpaTree);
        _ = @TypeOf(VulkanBackend.gemm);
        _ = @TypeOf(VulkanBackend.rmsNormBatched);
        _ = @TypeOf(VulkanBackend.ropeBatched);
        _ = @TypeOf(VulkanBackend.deltaNet);
        _ = @TypeOf(VulkanBackend.causalConv1dSilu);
        _ = @TypeOf(VulkanBackend.sync);
        _ = @TypeOf(VulkanBackend.beginBatch);
        _ = @TypeOf(VulkanBackend.endBatch);
        _ = @TypeOf(VulkanBackend.init);
        _ = @TypeOf(VulkanBackend.deinit);
        _ = @TypeOf(VulkanBackend.backendInfo);
        _ = @TypeOf(VulkanBackend.flushActivations);
        _ = @TypeOf(VulkanBackend.invalidateAct);
        _ = @TypeOf(VulkanBackend.invalidateWeight);
        _ = @TypeOf(VulkanBackend.allocKvSlice);
        _ = @TypeOf(VulkanBackend.freeKvSlice);
    }
}

test "Vulkan BufState enum" {
    const states = [_]VulkanBackend.BufState{ .clean, .dirty, .stale };
    try std.testing.expectEqual(@as(usize, 3), states.len);
}

test "VulkanBackend rope" {
    var vk_be = VulkanBackend.init(std.testing.allocator, 0) catch |err| {
        if (err == error.VulkanNotAvailable or err == error.VulkanInitFailed or err == error.NoVulkanDevice) return error.SkipZigTest;
        return err;
    };
    defer vk_be.deinit();

    // 1 head, head_dim=4, rope_dim=4, pos=1
    // Input: pair0=(1.0, 0.0), pair1=(0.0, 1.0) in split-complex layout
    var x = [_]f32{ 1.0, 0.0, 0.0, 1.0 };
    vk_be.rope(&x, 1, 1, 4, 4, 10000.0);
    vk_be.sync();
    // RoPE is a rotation, magnitude of each pair must be preserved
    const mag0 = @sqrt(x[0] * x[0] + x[2] * x[2]);
    const mag1 = @sqrt(x[1] * x[1] + x[3] * x[3]);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), mag0, 0.01);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), mag1, 0.01);
    // Verify rotation actually changed the values (not a no-op)
    try std.testing.expect(x[0] != 1.0);
    try std.testing.expect(x[2] != 0.0);
}

test "fuzz: all vulkan functions" {
    try std.testing.fuzz({}, struct {
        fn f(_: void, smith: *std.testing.Smith) !void {
            _ = smith;
            comptime {
                _ = &VulkanBackend.init;
                _ = &VulkanBackend.deinit;
                _ = &VulkanBackend.flushActivations;
                _ = &VulkanBackend.invalidateAct;
                _ = &VulkanBackend.invalidateWeight;
                _ = &VulkanBackend.gemv;
                _ = &VulkanBackend.rmsNorm;
                _ = &VulkanBackend.silu;
                _ = &VulkanBackend.gelu;
                _ = &VulkanBackend.add;
                _ = &VulkanBackend.gemvT;
                _ = &VulkanBackend.addScaled;
                _ = &VulkanBackend.addRmsNorm;
                _ = &VulkanBackend.mul;
                _ = &VulkanBackend.softmax;
                _ = &VulkanBackend.rope;
                _ = &VulkanBackend.embLookup;
                _ = &VulkanBackend.causalConv1dSilu;
                _ = &VulkanBackend.l2Norm;
                _ = &VulkanBackend.gemvNvfp4St;
                _ = &VulkanBackend.gemvMlxQ;
                _ = &VulkanBackend.gemvMxfp4St;
                _ = &VulkanBackend.gemvGptq;
                _ = &VulkanBackend.gemvAwq;
                _ = &VulkanBackend.gemvHqq;
                _ = &VulkanBackend.sigmoidMul;
                _ = &VulkanBackend.siluMul;
                _ = &VulkanBackend.geluMul;
                _ = &VulkanBackend.rmsNormMulti;
                _ = &VulkanBackend.deinterleave;
                _ = &VulkanBackend.splitQGate;
                _ = &VulkanBackend.gemvMulti;
                _ = &VulkanBackend.allocKvSlice;
                _ = &VulkanBackend.freeKvSlice;
                _ = &VulkanBackend.gemm;
                _ = &VulkanBackend.rmsNormBatched;
                _ = &VulkanBackend.ropeBatched;
                _ = &VulkanBackend.sdpaTree;
                _ = &VulkanBackend.sdpaPrefill;
                _ = &VulkanBackend.deltaNet;
                _ = &VulkanBackend.sync;
                _ = &VulkanBackend.beginBatch;
                _ = &VulkanBackend.endBatch;
                _ = &VulkanBackend.backendInfo;
                _ = &VulkanBackend.sdpa;
                _ = &VulkanBackend.sdpaPaged;
                _ = &VulkanBackend.sdpaWithStats;
            }
        }
    }.f, .{});
}

test "Vulkan releasePooledBuf keeps a buffer reserved while dispatches are recorded" {
    var be = VulkanBackend{};
    const buf: VulkanBackend.VkBuf = .{ .buf = @ptrFromInt(0x1000), .mem = @ptrFromInt(0x2000) };
    be.act_pool[0] = .{ .buf = buf, .size = 64, .in_use = true };
    be.act_pool_count = 1;

    // A recorded SDPA still reads this buffer: reusing it now would let the
    // next op's upload overwrite the KV data before the submit.
    be.cmd_recording = true;
    be.releasePooledBuf(buf);
    try std.testing.expect(be.act_pool[0].in_use);
    try std.testing.expect(be.act_pool[0].release_on_submit);

    // Nothing pending: the buffer is free at once.
    be.act_pool[0] = .{ .buf = buf, .size = 64, .in_use = true };
    be.cmd_recording = false;
    be.releasePooledBuf(buf);
    try std.testing.expect(!be.act_pool[0].in_use);
    try std.testing.expect(!be.act_pool[0].release_on_submit);
}

test "Vulkan syncHostRanges marks activations under a host-written output stale" {
    var be = VulkanBackend{};
    be.act_cache = std.AutoHashMap(usize, VulkanBackend.ActBuf).init(std.testing.allocator);
    defer be.act_cache.deinit();
    const vk_buf: VulkanBackend.VkBuf = .{ .buf = @ptrFromInt(0x1000), .mem = @ptrFromInt(0x2000) };

    var y: [64]f32 = @splat(0);
    var x: [64]f32 = @splat(0);
    var other: [64]f32 = @splat(0);
    try be.act_cache.put(@intFromPtr(&y), .{ .vk_buf = vk_buf, .size = @sizeOf(@TypeOf(y)), .state = .clean });
    try be.act_cache.put(@intFromPtr(&x), .{ .vk_buf = vk_buf, .size = @sizeOf(@TypeOf(x)), .state = .clean });
    try be.act_cache.put(@intFromPtr(&other), .{ .vk_buf = vk_buf, .size = @sizeOf(@TypeOf(other)), .state = .clean });

    // The op writes y[8..16] on the host: y's device copy is now old, so its
    // entry must be re-uploaded before the next GPU read. Inputs and
    // unrelated entries keep their state.
    const H = VulkanBackend.HostRange;
    be.syncHostRanges(&.{H.of(&x, @sizeOf(@TypeOf(x)))}, &.{H.of(y[8..].ptr, 8 * @sizeOf(f32))});
    try std.testing.expectEqual(VulkanBackend.BufState.stale, be.act_cache.get(@intFromPtr(&y)).?.state);
    try std.testing.expectEqual(VulkanBackend.BufState.clean, be.act_cache.get(@intFromPtr(&x)).?.state);
    try std.testing.expectEqual(VulkanBackend.BufState.clean, be.act_cache.get(@intFromPtr(&other)).?.state);
}
