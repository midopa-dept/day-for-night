// vkbw — Vulkan probes for MoE offload design on one consumer GPU.
//
// Measures, with GPU timestamps (and host clocks for round trips):
//   seq    : one shader reading a whole buffer, per memory kind (VRAM, host
//            write-combined, host cached, imported malloc memory)
//   gather : one dispatch reading N random expert-sized chunks (default
//            2,580,480 B = one Qwen3.6-35B Q6_K expert) from each memory kind
//   layers : L dispatches of k chunks each with a barrier between them
//            (one token's CPU-side experts read in place by the GPU)
//   copy   : vkCmdCopyBuffer host -> VRAM, whole sizes and k-region gathers
//   rt     : host submit -> GPU -> host wait round trip (empty, tiny dispatch,
//            fence wait vs busy poll)
// Output: TSV lines "test<TAB>kind<TAB>param<TAB>value<TAB>unit" on stdout.
//
// Build: glslc read.comp -o read.spv && g++ -O2 -std=c++17 vkbw.cpp -o vkbw -lvulkan
// Run:   ./vkbw [--size-mib 1024] [--chunk 2580480] [--k 8] [--layers 28] [--reps 10]
#include <vulkan/vulkan.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#define CK(x)                                                                          \
    do {                                                                               \
        VkResult r_ = (x);                                                             \
        if (r_ != VK_SUCCESS) {                                                        \
            fprintf(stderr, "vk error %d at %s:%d: %s\n", (int)r_, __FILE__, __LINE__, #x); \
            exit(2);                                                                   \
        }                                                                              \
    } while (0)

static VkInstance inst;
static VkPhysicalDevice phys;
static VkDevice dev;
static VkQueue queue;
static uint32_t qfam;
static VkPhysicalDeviceMemoryProperties memp;
static double ts_ns;  // ns per timestamp tick
static bool has_ext_host = false;
static VkDeviceSize host_align = 4096;
static PFN_vkGetMemoryHostPointerPropertiesEXT pGetHostPtrProps;

static double now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0 : v[v.size() / 2];
}
static double pct(std::vector<double> v, double q) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0 : v[std::min(v.size() - 1, (size_t)(q * v.size()))];
}

static void out(const char* t, const char* k, const std::string& p, double v, const char* u) {
    printf("%s\t%s\t%s\t%.4f\t%s\n", t, k, p.c_str(), v, u);
    fflush(stdout);
}

struct Buf {
    VkBuffer b = VK_NULL_HANDLE;
    VkDeviceMemory m = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    void* map = nullptr;
    void* host = nullptr;  // malloc'd backing for imported memory
    std::string kind;
    bool ok = false;
};

// kind: "vram" DEVICE_LOCAL only; "host_wc" HOST_VISIBLE|COHERENT, not DEVICE_LOCAL, not CACHED;
// "host_cached" HOST_VISIBLE|CACHED, not DEVICE_LOCAL; "import" VK_EXT_external_memory_host.
static int pick_type(uint32_t bits, VkMemoryPropertyFlags want, VkMemoryPropertyFlags avoid) {
    for (uint32_t i = 0; i < memp.memoryTypeCount; i++) {
        VkMemoryPropertyFlags f = memp.memoryTypes[i].propertyFlags;
        if ((bits & (1u << i)) && (f & want) == want && (f & avoid) == 0) return (int)i;
    }
    return -1;
}

static Buf make_buf(const std::string& kind, VkDeviceSize size, VkBufferUsageFlags usage) {
    Buf B;
    B.kind = kind;
    B.size = size;
    VkExternalMemoryBufferCreateInfo emb{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
    emb.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = size;
    bi.usage = usage;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (kind == "import") {
        if (!has_ext_host) return B;
        bi.pNext = &emb;
    }
    if (vkCreateBuffer(dev, &bi, nullptr, &B.b) != VK_SUCCESS) return B;
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(dev, B.b, &mr);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = mr.size;
    int t = -1;
    VkImportMemoryHostPointerInfoEXT imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT};
    if (kind == "vram") {
        t = pick_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
    } else if (kind == "host_wc") {
        t = pick_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    } else if (kind == "host_cached") {
        t = pick_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    } else if (kind == "import") {
        VkDeviceSize sz = (size + host_align - 1) / host_align * host_align;
        B.host = aligned_alloc((size_t)host_align, (size_t)sz);
        if (!B.host) return B;
        memset(B.host, 0x5a, (size_t)sz);
        VkMemoryHostPointerPropertiesEXT hp{VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
        if (pGetHostPtrProps(dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, B.host, &hp) != VK_SUCCESS) {
            fprintf(stderr, "import: host pointer properties failed\n");
            return B;
        }
        t = pick_type(mr.memoryTypeBits & hp.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
        imp.pHostPointer = B.host;
        ai.pNext = &imp;
        ai.allocationSize = sz;
    }
    if (t < 0) {
        fprintf(stderr, "%s: no memory type\n", kind.c_str());
        return B;
    }
    ai.memoryTypeIndex = (uint32_t)t;
    VkResult r = vkAllocateMemory(dev, &ai, nullptr, &B.m);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "%s: allocate %llu MiB failed (%d)\n", kind.c_str(), (unsigned long long)(size >> 20), (int)r);
        return B;
    }
    CK(vkBindBufferMemory(dev, B.b, B.m, 0));
    if (kind == "host_wc" || kind == "host_cached") {
        CK(vkMapMemory(dev, B.m, 0, VK_WHOLE_SIZE, 0, &B.map));
        memset(B.map, 0x5a, (size_t)size);
    }
    fprintf(stderr, "%s: %llu MiB in memory type %d (flags 0x%x, heap %u)\n", kind.c_str(), (unsigned long long)(size >> 20), t,
            memp.memoryTypes[t].propertyFlags, memp.memoryTypes[t].heapIndex);
    B.ok = true;
    return B;
}

static VkCommandPool pool;
static VkQueryPool qpool;
static VkFence fence;

static VkCommandBuffer begin_cb() {
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool = pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    VkCommandBuffer cb;
    CK(vkAllocateCommandBuffers(dev, &ai, &cb));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    CK(vkBeginCommandBuffer(cb, &bi));
    return cb;
}

static void submit_wait(VkCommandBuffer cb, bool poll = false) {
    CK(vkEndCommandBuffer(cb));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    CK(vkResetFences(dev, 1, &fence));
    CK(vkQueueSubmit(queue, 1, &si, fence));
    if (poll) {
        while (vkGetFenceStatus(dev, fence) == VK_NOT_READY) {
        }
    } else {
        CK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
    }
    vkFreeCommandBuffers(dev, pool, 1, &cb);
}

static std::vector<uint64_t> read_ts(uint32_t n) {
    std::vector<uint64_t> v(n);
    CK(vkGetQueryPoolResults(dev, qpool, 0, n, n * sizeof(uint64_t), v.data(), sizeof(uint64_t),
                             VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
    return v;
}

// compute pipeline
static VkDescriptorSetLayout dsl;
static VkPipelineLayout pl;
static VkPipeline pipe;
static VkDescriptorPool dpool;

struct PC {
    uint32_t chunk_len, wg_per_chunk, idx_off;
};

static std::vector<char> read_file(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "cannot open %s\n", path);
        exit(2);
    }
    std::vector<char> d;
    char buf[65536];
    size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) d.insert(d.end(), buf, buf + n);
    fclose(f);
    return d;
}

static void make_pipeline(const char* spv) {
    VkDescriptorSetLayoutBinding b[3]{};
    for (int i = 0; i < 3; i++) {
        b[i].binding = (uint32_t)i;
        b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        b[i].descriptorCount = 1;
        b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dci.bindingCount = 3;
    dci.pBindings = b;
    CK(vkCreateDescriptorSetLayout(dev, &dci, nullptr, &dsl));
    VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PC)};
    VkPipelineLayoutCreateInfo pci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pci.setLayoutCount = 1;
    pci.pSetLayouts = &dsl;
    pci.pushConstantRangeCount = 1;
    pci.pPushConstantRanges = &pr;
    CK(vkCreatePipelineLayout(dev, &pci, nullptr, &pl));
    std::vector<char> code = read_file(spv);
    VkShaderModuleCreateInfo sci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    sci.codeSize = code.size();
    sci.pCode = (const uint32_t*)code.data();
    VkShaderModule sm;
    CK(vkCreateShaderModule(dev, &sci, nullptr, &sm));
    VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = sm;
    cpi.stage.pName = "main";
    cpi.layout = pl;
    CK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpi, nullptr, &pipe));
    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 64};
    VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpi.maxSets = 16;
    dpi.poolSizeCount = 1;
    dpi.pPoolSizes = &ps;
    CK(vkCreateDescriptorPool(dev, &dpi, nullptr, &dpool));
}

static VkDescriptorSet make_set(const Buf& src, const Buf& dst, const Buf& idx) {
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = dpool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &dsl;
    VkDescriptorSet s;
    CK(vkAllocateDescriptorSets(dev, &ai, &s));
    VkDescriptorBufferInfo bi[3] = {{src.b, 0, VK_WHOLE_SIZE}, {dst.b, 0, VK_WHOLE_SIZE}, {idx.b, 0, VK_WHOLE_SIZE}};
    VkWriteDescriptorSet w[3]{};
    for (int i = 0; i < 3; i++) {
        w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[i].dstSet = s;
        w[i].dstBinding = (uint32_t)i;
        w[i].descriptorCount = 1;
        w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w[i].pBufferInfo = &bi[i];
    }
    vkUpdateDescriptorSets(dev, 3, w, 0, nullptr);
    return s;
}

static void barrier(VkCommandBuffer cb) {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
}

int main(int argc, char** argv) {
    uint64_t size_mib = 1024, chunk = 2580480;
    int k = 8, layers = 28, reps = 10, rt_iters = 2000;
    const char* spv = "read.spv";
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string a = argv[i];
        if (a == "--size-mib") size_mib = strtoull(argv[i + 1], nullptr, 10);
        else if (a == "--chunk") chunk = strtoull(argv[i + 1], nullptr, 10);
        else if (a == "--k") k = atoi(argv[i + 1]);
        else if (a == "--layers") layers = atoi(argv[i + 1]);
        else if (a == "--reps") reps = atoi(argv[i + 1]);
        else if (a == "--rt-iters") rt_iters = atoi(argv[i + 1]);
        else if (a == "--spv") spv = argv[i + 1];
    }
    chunk = chunk / 16 * 16;
    VkDeviceSize SZ = (VkDeviceSize)size_mib << 20;

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "vkbw";
    app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    CK(vkCreateInstance(&ici, nullptr, &inst));
    uint32_t n = 0;
    CK(vkEnumeratePhysicalDevices(inst, &n, nullptr));
    std::vector<VkPhysicalDevice> pds(n);
    CK(vkEnumeratePhysicalDevices(inst, &n, pds.data()));
    phys = VK_NULL_HANDLE;
    for (auto p : pds) {
        VkPhysicalDeviceProperties pp;
        vkGetPhysicalDeviceProperties(p, &pp);
        fprintf(stderr, "device: %s type %d\n", pp.deviceName, (int)pp.deviceType);
        if (phys == VK_NULL_HANDLE && pp.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) phys = p;
    }
    if (phys == VK_NULL_HANDLE) {
        fprintf(stderr, "no discrete GPU\n");
        return 2;
    }
    VkPhysicalDeviceProperties pp;
    vkGetPhysicalDeviceProperties(phys, &pp);
    ts_ns = pp.limits.timestampPeriod;
    printf("#device\t%s\tdriver 0x%x\tapi %u.%u.%u\n", pp.deviceName, pp.driverVersion, VK_VERSION_MAJOR(pp.apiVersion),
           VK_VERSION_MINOR(pp.apiVersion), VK_VERSION_PATCH(pp.apiVersion));
    vkGetPhysicalDeviceMemoryProperties(phys, &memp);
    for (uint32_t i = 0; i < memp.memoryHeapCount; i++)
        printf("#heap\t%u\t%llu MiB\tflags 0x%x\n", i, (unsigned long long)(memp.memoryHeaps[i].size >> 20), memp.memoryHeaps[i].flags);
    for (uint32_t i = 0; i < memp.memoryTypeCount; i++)
        printf("#type\t%u\theap %u\tflags 0x%x\n", i, memp.memoryTypes[i].heapIndex, memp.memoryTypes[i].propertyFlags);

    uint32_t ne = 0;
    vkEnumerateDeviceExtensionProperties(phys, nullptr, &ne, nullptr);
    std::vector<VkExtensionProperties> exts(ne);
    vkEnumerateDeviceExtensionProperties(phys, nullptr, &ne, exts.data());
    for (auto& e : exts)
        if (!strcmp(e.extensionName, VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME)) has_ext_host = true;
    if (has_ext_host) {
        VkPhysicalDeviceExternalMemoryHostPropertiesEXT hp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT};
        VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        p2.pNext = &hp;
        vkGetPhysicalDeviceProperties2(phys, &p2);
        host_align = std::max<VkDeviceSize>(4096, hp.minImportedHostPointerAlignment);
    }
    printf("#ext_host\t%d\talign %llu\n", (int)has_ext_host, (unsigned long long)host_align);

    std::vector<VkQueueFamilyProperties> qf;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &n, nullptr);
    qf.resize(n);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &n, qf.data());
    qfam = UINT32_MAX;
    for (uint32_t i = 0; i < n; i++)
        if ((qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && qf[i].timestampValidBits > 0) {
            qfam = i;
            break;  // first compute-capable family (graphics+compute on RADV), like ggml-vulkan
        }
    if (qfam == UINT32_MAX) {
        fprintf(stderr, "no compute queue with timestamps\n");
        return 2;
    }
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = qfam;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    const char* dexts[] = {VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME};
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = has_ext_host ? 1 : 0;
    dci.ppEnabledExtensionNames = dexts;
    CK(vkCreateDevice(phys, &dci, nullptr, &dev));
    vkGetDeviceQueue(dev, qfam, 0, &queue);
    if (has_ext_host)
        pGetHostPtrProps = (PFN_vkGetMemoryHostPointerPropertiesEXT)vkGetDeviceProcAddr(dev, "vkGetMemoryHostPointerPropertiesEXT");

    VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpi.queueFamilyIndex = qfam;
    CK(vkCreateCommandPool(dev, &cpi, nullptr, &pool));
    VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpi.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpi.queryCount = 256;
    CK(vkCreateQueryPool(dev, &qpi, nullptr, &qpool));
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    CK(vkCreateFence(dev, &fci, nullptr, &fence));
    make_pipeline(spv);

    const VkBufferUsageFlags U = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    std::vector<Buf> srcs;
    for (const char* kd : {"vram", "host_wc", "host_cached", "import"}) {
        Buf b = make_buf(kd, SZ, U);
        if (!b.ok && std::string(kd) != "vram") b = make_buf(kd, SZ / 2, U);  // host heaps can be capped
        if (b.ok) srcs.push_back(b);
        else out("alloc", kd, std::to_string(size_mib) + "MiB", 0, "fail");
    }
    if (srcs.empty() || srcs[0].kind != "vram") {
        fprintf(stderr, "no VRAM buffer\n");
        return 2;
    }
    Buf dst = make_buf("vram", 4096, U);
    // index buffer is host-visible so we can rewrite chunk offsets between tests
    Buf idx = make_buf("host_wc", 65536, U);
    if (!dst.ok || !idx.ok) return 2;
    uint32_t* idxp = (uint32_t*)idx.map;

    // fill VRAM from host_wc (so it is not all zero pages)
    {
        VkCommandBuffer cb = begin_cb();
        for (auto& s : srcs)
            if (s.kind == "host_wc") {
                VkBufferCopy r{0, 0, std::min(s.size, srcs[0].size)};
                vkCmdCopyBuffer(cb, s.b, srcs[0].b, 1, &r);
            }
        submit_wait(cb);
    }

    std::vector<VkDescriptorSet> sets;
    for (auto& s : srcs) sets.push_back(make_set(s, dst, idx));

    auto dispatch = [&](VkCommandBuffer cb, VkDescriptorSet set, uint32_t nchunks, uint32_t chunk_vec4, uint32_t wgpc, uint32_t idx_off = 0) {
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &set, 0, nullptr);
        PC pc{chunk_vec4, wgpc, idx_off};
        vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
        vkCmdDispatch(cb, nchunks * wgpc, 1, 1);
    };

    std::mt19937_64 rng(12345);
    auto rand_chunks = [&](VkDeviceSize bufsize, int m) {
        uint64_t slots = bufsize / chunk;  // chunk-aligned non-overlapping slots
        std::vector<uint64_t> all(slots);
        for (uint64_t i = 0; i < slots; i++) all[i] = i;
        std::shuffle(all.begin(), all.end(), rng);
        for (int i = 0; i < m; i++) idxp[i] = (uint32_t)(all[(size_t)i % slots] * chunk / 16);
    };

    // 1) sequential read of whole buffer
    for (size_t si = 0; si < srcs.size(); si++) {
        auto& s = srcs[si];
        idxp[0] = 0;
        uint32_t len = (uint32_t)(s.size / 16);
        std::vector<double> gbs;
        for (int r = 0; r < reps + 1; r++) {
            VkCommandBuffer cb = begin_cb();
            vkCmdResetQueryPool(cb, qpool, 0, 2);
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, 0);
            dispatch(cb, sets[si], 1, len, 8192);
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 1);
            submit_wait(cb);
            auto t = read_ts(2);
            if (r > 0) gbs.push_back((double)s.size / ((t[1] - t[0]) * ts_ns));
        }
        out("seq", s.kind.c_str(), std::to_string(s.size >> 20) + "MiB", median(gbs), "GB/s");
    }

    // 2) gather: m random chunks in one dispatch
    uint32_t cv = (uint32_t)(chunk / 16);
    for (int m : {k, k * layers}) {
        for (int wgpc : {16, 64}) {
            for (size_t si = 0; si < srcs.size(); si++) {
                auto& s = srcs[si];
                std::vector<double> gbs;
                for (int r = 0; r < reps + 1; r++) {
                    rand_chunks(s.size, m);
                    VkCommandBuffer cb = begin_cb();
                    vkCmdResetQueryPool(cb, qpool, 0, 2);
                    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, 0);
                    dispatch(cb, sets[si], (uint32_t)m, cv, (uint32_t)wgpc);
                    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 1);
                    submit_wait(cb);
                    auto t = read_ts(2);
                    if (r > 0) gbs.push_back((double)m * chunk / ((t[1] - t[0]) * ts_ns));
                }
                out("gather", s.kind.c_str(), "m=" + std::to_string(m) + ",wgpc=" + std::to_string(wgpc), median(gbs), "GB/s");
            }
        }
    }

    // 3) layers: L dispatches of k chunks with barriers (one token, experts read in place)
    for (size_t si = 0; si < srcs.size(); si++) {
        auto& s = srcs[si];
        std::vector<double> ms;
        for (int r = 0; r < reps + 1; r++) {
            // each layer reads its own k chunks (idx holds layers*k distinct offsets)
            rand_chunks(s.size, k * layers);
            VkCommandBuffer cb = begin_cb();
            vkCmdResetQueryPool(cb, qpool, 0, 2);
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, 0);
            for (int l = 0; l < layers; l++) {
                dispatch(cb, sets[si], (uint32_t)k, cv, 64, (uint32_t)(l * k));  // distinct chunks per layer
                barrier(cb);
            }
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 1);
            submit_wait(cb);
            auto t = read_ts(2);
            if (r > 0) ms.push_back((t[1] - t[0]) * ts_ns / 1e6);
        }
        double bytes = (double)k * layers * chunk;
        out("layers", s.kind.c_str(), "L=" + std::to_string(layers) + ",k=" + std::to_string(k), median(ms), "ms");
        out("layers_bw", s.kind.c_str(), "L=" + std::to_string(layers) + ",k=" + std::to_string(k), bytes / (median(ms) * 1e6), "GB/s");
    }

    // 4) copies host -> VRAM
    for (size_t si = 1; si < srcs.size(); si++) {
        auto& s = srcs[si];
        for (VkDeviceSize sz : {(VkDeviceSize)chunk, (VkDeviceSize)chunk * k, (VkDeviceSize)256 << 20, s.size}) {
            sz = std::min(sz, std::min(s.size, srcs[0].size));
            std::vector<double> gbs, us;
            for (int r = 0; r < reps + 1; r++) {
                VkCommandBuffer cb = begin_cb();
                vkCmdResetQueryPool(cb, qpool, 0, 2);
                vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, 0);
                VkBufferCopy rg{0, 0, sz};
                vkCmdCopyBuffer(cb, s.b, srcs[0].b, 1, &rg);
                vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 1);
                submit_wait(cb);
                auto t = read_ts(2);
                if (r > 0) {
                    double ns = (t[1] - t[0]) * ts_ns;
                    gbs.push_back((double)sz / ns);
                    us.push_back(ns / 1e3);
                }
            }
            std::string p = std::to_string(sz) + "B";
            out("copy", s.kind.c_str(), p, median(gbs), "GB/s");
            out("copy_us", s.kind.c_str(), p, median(us), "us");
        }
        // k random regions in one vkCmdCopyBuffer (one layer's missing experts)
        std::vector<double> gbs;
        for (int r = 0; r < reps + 1; r++) {
            rand_chunks(std::min(s.size, srcs[0].size), 2 * k);
            std::vector<VkBufferCopy> rg(k);
            for (int i = 0; i < k; i++) rg[i] = {(VkDeviceSize)idxp[i] * 16, (VkDeviceSize)idxp[k + i] * 16, chunk};
            VkCommandBuffer cb = begin_cb();
            vkCmdResetQueryPool(cb, qpool, 0, 2);
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, 0);
            vkCmdCopyBuffer(cb, s.b, srcs[0].b, (uint32_t)k, rg.data());
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 1);
            submit_wait(cb);
            auto t = read_ts(2);
            if (r > 0) gbs.push_back((double)k * chunk / ((t[1] - t[0]) * ts_ns));
        }
        out("copy_regions", s.kind.c_str(), "k=" + std::to_string(k), median(gbs), "GB/s");
    }

    // 5) round trips (host clock)
    for (int mode = 0; mode < 4; mode++) {
        // 0 empty+wait, 1 tiny dispatch+wait, 2 empty+poll, 3 tiny dispatch+poll
        bool tiny = mode & 1, poll = mode & 2;
        std::vector<double> us;
        idxp[0] = 0;
        for (int i = 0; i < rt_iters + 50; i++) {
            double t0 = now_us();
            VkCommandBuffer cb = begin_cb();
            if (tiny) dispatch(cb, sets[0], 1, 512, 1);  // reads 8 KiB, like one hidden vector
            submit_wait(cb, poll);
            double t1 = now_us();
            if (i >= 50) us.push_back(t1 - t0);
        }
        const char* names[] = {"empty_wait", "tiny_wait", "empty_poll", "tiny_poll"};
        out("rt_p50", names[mode], "n=" + std::to_string(rt_iters), median(us), "us");
        out("rt_p90", names[mode], "n=" + std::to_string(rt_iters), pct(us, 0.9), "us");
    }

    vkDeviceWaitIdle(dev);
    fprintf(stderr, "done\n");
    return 0;
}
