/* waeq_vk.c: the compute host of waeq's shaders. The interface is in waeq_vk.h.
 *
 * One queue, one command buffer for the batch, one for copies, one fence. Every submit waits,
 * so nothing in flight is ever touched: a buffer is freed, a descriptor pool reset and a
 * buffer written only when the queue is idle.
 */
#include "waeq_vk.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <vulkan/vulkan.h>

#define POOL_SETS 1024
/* Recorded batches kept at once: one is run again while another is being recorded. */
#define SLOTS 8
#define DUMMY_BYTES 16
#define STAGE_BYTES ((uint64_t)32 << 20)
/* A submit that has not finished in this time is a shader that does not terminate. */
#define WAIT_NS ((uint64_t)600 << 30)

/* One recorded batch: its command buffer, the descriptor pools its dispatches were given, and
 * the buffers its dispatches bind, a dispatch a entry. */
typedef struct Slot {
    VkCommandBuffer cmd;
    VkDescriptorPool *pools;
    int n_pools, cap_pools;
    uint32_t sets_left; /* free sets in the last pool */
    int recorded;
    uint32_t dispatches;
    uint32_t *pins; /* the ids of the buffers its dispatches bind */
    int n_pins, cap_pins;
} Slot;

typedef struct {
    VkBuffer handle;
    VkDeviceMemory memory;
    void *map; /* NULL unless the host can see the memory */
    uint64_t size;
    int coherent;
    int live;
    int dead; /* freed by the caller, and kept only while a recorded batch binds it */
    uint32_t pins; /* the dispatches recorded that bind it */
} Buf;

static void destroy_buffer(WqVk *v, Buf *b);
static void forget_pins(WqVk *v, Slot *slot);

struct WqVk {
    VkInstance instance;
    VkPhysicalDevice physical;
    VkPhysicalDeviceProperties props;
    VkPhysicalDeviceMemoryProperties memory;
    uint32_t family;
    VkDevice device;
    VkQueue queue;
    VkCommandPool pool;
    VkCommandBuffer xfer; /* a copy between the staging buffer and a buffer in device memory */
    VkFence fence;
    VkDescriptorSetLayout set_layout;
    VkPipelineLayout pipe_layout;
    Slot slots[SLOTS];
    int recording; /* -1 when none; else the slot a batch is being recorded into */
    Buf *bufs; /* bufs[0] is bound wherever a dispatch passes 0 */
    int n_bufs, cap_bufs;
    VkPipeline *pipes;
    uint32_t *push_bytes;
    int n_pipes, cap_pipes;
    uint32_t staging; /* the staging buffer's id, 0 until a copy needs it */
};

static char last_error[512];

static void set_error(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(last_error, sizeof last_error, fmt, ap);
    va_end(ap);
}

static void clear_error(void) {
    last_error[0] = '\0';
}

const char *wq_error(void) {
    return last_error;
}

/* Call a Vulkan function and return 0, or NULL, from the enclosing function when it fails. */
#define TRY(expr) \
    do { \
        VkResult result_ = (expr); \
        if (result_ != VK_SUCCESS) { \
            set_error("%s: Vulkan result %d", #expr, (int)result_); \
            return 0; \
        } \
    } while (0)
#define TRY_NULL(expr) \
    do { \
        VkResult result_ = (expr); \
        if (result_ != VK_SUCCESS) { \
            set_error("%s: Vulkan result %d", #expr, (int)result_); \
            return NULL; \
        } \
    } while (0)

static int device_score(VkPhysicalDeviceType type) {
    switch (type) {
        case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:
            return 3;
        case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU:
            return 2;
        case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:
            return 1;
        default:
            return 0;
    }
}

static const char *device_kind(VkPhysicalDeviceType type) {
    switch (type) {
        case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:
            return "discrete";
        case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU:
            return "integrated";
        case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:
            return "virtual";
        default:
            return "cpu";
    }
}

static int make_instance(VkInstance *out) {
    VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
                             .pEngineName = "waeq",
                             .apiVersion = VK_API_VERSION_1_1};
    VkInstanceCreateInfo info = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app};
    const char *layer = "VK_LAYER_KHRONOS_validation";
    const char *validate = getenv("WQ_VK_VALIDATE");
    if (validate && *validate) {
        uint32_t n = 0;
        VkLayerProperties *props = NULL;
        if (vkEnumerateInstanceLayerProperties(&n, NULL) == VK_SUCCESS && n &&
            (props = calloc(n, sizeof *props)) != NULL &&
            vkEnumerateInstanceLayerProperties(&n, props) == VK_SUCCESS) {
            for (uint32_t i = 0; i < n; i++)
                if (!strcmp(props[i].layerName, layer)) {
                    info.enabledLayerCount = 1;
                    info.ppEnabledLayerNames = &layer;
                }
        }
        free(props);
    }
    TRY(vkCreateInstance(&info, NULL, out));
    return 1;
}

int wq_devices(char *out, size_t cap) {
    clear_error();
    out[0] = '\0';
    VkInstance instance;
    if (!make_instance(&instance))
        return 0;
    uint32_t n = 0;
    VkResult counted = vkEnumeratePhysicalDevices(instance, &n, NULL);
    if (counted != VK_SUCCESS || !n) {
        set_error("no Vulkan device: vkEnumeratePhysicalDevices gave %d", (int)counted);
        vkDestroyInstance(instance, NULL);
        return 0;
    }
    VkPhysicalDevice *devices = calloc(n, sizeof *devices);
    if (!devices) {
        set_error("out of memory");
        vkDestroyInstance(instance, NULL);
        return 0;
    }
    vkEnumeratePhysicalDevices(instance, &n, devices);
    size_t used = 0;
    for (uint32_t i = 0; i < n && used + 1 < cap; i++) {
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(devices[i], &props);
        int written = snprintf(out + used, cap - used, "%u\t%s\t%s\n", i, props.deviceName,
                               device_kind(props.deviceType));
        if (written < 0)
            break;
        used += (size_t)written;
    }
    out[used] = '\0';
    free(devices);
    vkDestroyInstance(instance, NULL);
    return 1;
}

/* The device to open: `index`, WQ_VK_DEVICE in the environment over it, else the best one. */
static int wanted_device(VkPhysicalDevice *devices, uint32_t n, int index, uint32_t *out) {
    uint32_t best = 0;
    for (uint32_t i = 1; i < n; i++) {
        VkPhysicalDeviceProperties a, b;
        vkGetPhysicalDeviceProperties(devices[best], &a);
        vkGetPhysicalDeviceProperties(devices[i], &b);
        if (device_score(b.deviceType) > device_score(a.deviceType))
            best = i;
    }
    const char *from_env = getenv("WQ_VK_DEVICE");
    if (from_env && *from_env)
        index = atoi(from_env);
    if (index >= (int)n) {
        set_error("there is no device %d: this system has %u", index, n);
        return 0;
    }
    *out = index < 0 ? best : (uint32_t)index;
    return 1;
}

static void teardown(WqVk *v) {
    if (v->device) {
        vkDeviceWaitIdle(v->device);
        for (int i = 0; i < v->n_bufs; i++)
            if (v->bufs[i].live)
                destroy_buffer(v, &v->bufs[i]);
        for (int slot = 0; slot < SLOTS; slot++)
            for (int i = 0; i < v->slots[slot].n_pools; i++)
                vkDestroyDescriptorPool(v->device, v->slots[slot].pools[i], NULL);
        for (int i = 0; i < v->n_pipes; i++)
            vkDestroyPipeline(v->device, v->pipes[i], NULL);
        vkDestroyPipelineLayout(v->device, v->pipe_layout, NULL);
        vkDestroyDescriptorSetLayout(v->device, v->set_layout, NULL);
        vkDestroyFence(v->device, v->fence, NULL);
        vkDestroyCommandPool(v->device, v->pool, NULL);
        vkDestroyDevice(v->device, NULL);
    }
    if (v->instance)
        vkDestroyInstance(v->instance, NULL);
    free(v->bufs);
    for (int slot = 0; slot < SLOTS; slot++) {
        free(v->slots[slot].pools);
        free(v->slots[slot].pins);
    }
    free(v->pipes);
    free(v->push_bytes);
    free(v);
}

/* What a buffer is for, which says what memory it wants. */
enum { MAPPED, DEVICE_MEMORY, STAGING };

/* The memory types a buffer could take, the most wanted first.
 *
 * A buffer the host maps wants memory it can see without a copy: on an APU, or a GPU with a
 * large BAR, that is the device's own memory as well, and the device's own comes first, the GPU
 * being what reads most of them. A buffer in device memory wants the device's own first, with
 * no window for the host, and takes whatever it can map where the device has none: there, and
 * only there, do the copies through the staging buffer run. The staging buffer is the host's,
 * and wants memory the host caches: read back uncached, a buffer comes at 215 MB/s on the
 * Radeon here, where memory the host caches gives 25 GB/s. Among the device's own types, a
 * buffer the host maps takes the one it caches first, for the same reason. Where the GPU is
 * integrated, its memory being the host's own, such a buffer takes the type the host caches
 * before the device's own uncached one, with nothing lost at the GPU's end: a step under
 * `equations` reads the whole archive from one, and takes the same under either.
 *
 * Where the two are not the host's own memory split one way, that order costs: a Windows iGPU
 * whose firmware has carved most of the RAM out as the device's own keeps what the host caches
 * in what the system has left, some 16 GiB of 128, and a model holding more than that is refused
 * at submit. WQ_VK_LOCAL_FIRST in the environment takes the device's own, host-visible type
 * before the host's cached one, where that is: what the host writes into it, it writes
 * uncached. */
static void memory_types_in_order(const WqVk *v, int want, uint32_t bits, uint32_t *order, int *count) {
    const uint32_t host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
    const uint32_t coherent = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const uint32_t local = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    const uint32_t cached = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    /* Each pass: the properties wanted, and the ones refused. */
    const uint32_t mapped[][2] = {   // a discrete GPU: its own memory first
        {local | host | coherent | cached, 0},
        {local | host | coherent, 0},
        {host | coherent | cached, 0},
        {host | coherent, 0},
        {local | host, 0},
        {host, 0},
    };
    const uint32_t shared[][2] = {    // an integrated one: what the host caches first
        {local | host | coherent | cached, 0},
        {host | coherent | cached, 0},
        {local | host | coherent, 0},
        {host | coherent, 0},
        {local | host, 0},
        {host, 0},
    };
    const uint32_t shared_local_first[][2] = {   // the same, the device's own before what the host caches
        {local | host | coherent | cached, 0},
        {local | host | coherent, 0},
        {host | coherent | cached, 0},
        {host | coherent, 0},
        {local | host, 0},
        {host, 0},
    };
    const uint32_t own[][2] = {
        {local, host},
        {local, 0},
        {host | coherent, 0},
        {host, 0},
    };
    const uint32_t staging[][2] = {
        {host | coherent | cached, 0},
        {host | cached, 0},
        {host | coherent, 0},
        {local | host | coherent, 0},
        {host, 0},
    };
    const int local_first = want == MAPPED && getenv("WQ_VK_LOCAL_FIRST") != NULL;
    const uint32_t(*passes)[2] =
        want == DEVICE_MEMORY ? own : want == STAGING ? staging
        : v->props.deviceType != VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? mapped
        : local_first ? shared_local_first : shared;
    const int counts[] = {6, 4, 5};
    int n = 0;
    for (int p = 0; p < counts[want]; p++)
        for (uint32_t t = 0; t < v->memory.memoryTypeCount; t++) {
            uint32_t flags = v->memory.memoryTypes[t].propertyFlags;
            if (!(bits & (1u << t)) || (flags & passes[p][0]) != passes[p][0] || (flags & passes[p][1]))
                continue;
            int seen = 0;
            for (int i = 0; i < n; i++)
                if (order[i] == t)
                    seen = 1;
            if (!seen)
                order[n++] = t;
        }
    *count = n;
}

static Buf *live_buffer(WqVk *v, uint32_t buffer) {
    if (!buffer || buffer >= (uint32_t)v->n_bufs || !v->bufs[buffer].live || v->bufs[buffer].dead) {
        set_error("there is no buffer %u", buffer);
        return NULL;
    }
    return &v->bufs[buffer];
}

static void destroy_buffer(WqVk *v, Buf *b) {
    if (b->map)
        vkUnmapMemory(v->device, b->memory);
    vkDestroyBuffer(v->device, b->handle, NULL);
    vkFreeMemory(v->device, b->memory, NULL);
    memset(b, 0, sizeof *b);
}

/* A dispatch of the batch recorded in `slot` no longer binds this buffer: freed by its caller,
 * it goes when the last of them is gone. */
static void unpin(WqVk *v, uint32_t buffer) {
    Buf *b = &v->bufs[buffer];
    if (--b->pins == 0 && b->dead)
        destroy_buffer(v, b);
}

static uint32_t make_buffer(WqVk *v, uint64_t size, int want) {
    int slot = -1;
    for (int i = 0; i < v->n_bufs; i++)
        if (!v->bufs[i].live) {
            slot = i;
            break;
        }
    if (slot < 0) {
        if (v->n_bufs == v->cap_bufs) {
            int cap = v->cap_bufs ? v->cap_bufs * 2 : 64;
            Buf *grown = realloc(v->bufs, (size_t)cap * sizeof *grown);
            if (!grown) {
                set_error("out of memory");
                return 0;
            }
            v->bufs = grown;
            v->cap_bufs = cap;
        }
        slot = v->n_bufs++;
    }
    Buf *b = &v->bufs[slot];
    memset(b, 0, sizeof *b);
    VkBufferCreateInfo info = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 1,
        .pQueueFamilyIndices = &v->family,
    };
    if (vkCreateBuffer(v->device, &info, NULL, &b->handle) != VK_SUCCESS) {
        set_error("a buffer of %llu bytes was refused", (unsigned long long)size);
        return 0;
    }
    VkMemoryRequirements needs;
    vkGetBufferMemoryRequirements(v->device, b->handle, &needs);
    uint32_t order[VK_MAX_MEMORY_TYPES];
    int types = 0;
    memory_types_in_order(v, want, needs.memoryTypeBits, order, &types);
    uint32_t flags = 0;
    for (int t = 0; t < types && !b->memory; t++) {
        VkMemoryAllocateInfo alloc = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .allocationSize = needs.size,
            .memoryTypeIndex = order[t],
        };
        if (vkAllocateMemory(v->device, &alloc, NULL, &b->memory) == VK_SUCCESS)
            flags = v->memory.memoryTypes[order[t]].propertyFlags;
        else
            b->memory = VK_NULL_HANDLE;
    }
    if (!b->memory) {
        vkDestroyBuffer(v->device, b->handle, NULL);
        b->handle = VK_NULL_HANDLE;
        set_error("no memory of a usable type is left for a buffer of %llu bytes", (unsigned long long)size);
        return 0;
    }
    vkBindBufferMemory(v->device, b->handle, b->memory, 0);
    b->coherent = (flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
    if (flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)
        vkMapMemory(v->device, b->memory, 0, VK_WHOLE_SIZE, 0, &b->map);
    b->size = size;
    b->live = 1;
    return (uint32_t)slot;
}

WqVk *wq_create(int index) {
    clear_error();
    WqVk *v = calloc(1, sizeof *v);
    if (!v) {
        set_error("out of memory");
        return NULL;
    }
    /* Open one object after another; whatever was opened is closed again when one refuses. */
#define OPEN(call) \
    do { \
        if ((call) != VK_SUCCESS) { \
            set_error("%s was refused", #call); \
            teardown(v); \
            return NULL; \
        } \
    } while (0)
    if (!make_instance(&v->instance)) {
        teardown(v);
        return NULL;
    }
    uint32_t n = 0;
    if (vkEnumeratePhysicalDevices(v->instance, &n, NULL) != VK_SUCCESS || !n) {
        set_error("no Vulkan device");
        teardown(v);
        return NULL;
    }
    VkPhysicalDevice *devices = calloc(n, sizeof *devices);
    if (!devices) {
        set_error("out of memory");
        teardown(v);
        return NULL;
    }
    vkEnumeratePhysicalDevices(v->instance, &n, devices);
    uint32_t chosen = 0;
    int wanted = wanted_device(devices, n, index, &chosen);
    if (wanted) {
        v->physical = devices[chosen];
        vkGetPhysicalDeviceProperties(v->physical, &v->props);
        vkGetPhysicalDeviceMemoryProperties(v->physical, &v->memory);
    }
    free(devices);
    if (!wanted) {
        teardown(v);
        return NULL;
    }

    uint32_t families = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(v->physical, &families, NULL);
    VkQueueFamilyProperties *queues = calloc(families ? families : 1, sizeof *queues);
    if (!queues) {
        set_error("out of memory");
        teardown(v);
        return NULL;
    }
    vkGetPhysicalDeviceQueueFamilyProperties(v->physical, &families, queues);
    for (uint32_t i = 0; i < families; i++)
        if (queues[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            v->family = i;
            break;
        }
    free(queues);

    float priority = 1.0f;
    VkDeviceQueueCreateInfo queue = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = v->family,
        .queueCount = 1,
        .pQueuePriorities = &priority,
    };
    VkDeviceCreateInfo device = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &queue,
    };
    if (vkCreateDevice(v->physical, &device, NULL, &v->device) != VK_SUCCESS) {
        v->device = VK_NULL_HANDLE;
        set_error("the device would not open");
        teardown(v);
        return NULL;
    }
    vkGetDeviceQueue(v->device, v->family, 0, &v->queue);

    VkDescriptorSetLayoutBinding bindings[WQ_BINDINGS];
    for (int i = 0; i < WQ_BINDINGS; i++)
        bindings[i] = (VkDescriptorSetLayoutBinding){
            .binding = (uint32_t)i,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        };
    VkDescriptorSetLayoutCreateInfo set_layout = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = WQ_BINDINGS,
        .pBindings = bindings,
    };
    VkPushConstantRange push = {.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = WQ_PUSH_MAX};
    VkPipelineLayoutCreateInfo pipe_layout = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &v->set_layout,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &push,
    };
    VkCommandPoolCreateInfo pool = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = v->family,
    };
    VkCommandBufferAllocateInfo alloc = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = SLOTS + 1,
    };
    VkCommandBuffer commands[SLOTS + 1];
    VkFenceCreateInfo fence = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    OPEN(vkCreateDescriptorSetLayout(v->device, &set_layout, NULL, &v->set_layout));
    OPEN(vkCreatePipelineLayout(v->device, &pipe_layout, NULL, &v->pipe_layout));
    OPEN(vkCreateCommandPool(v->device, &pool, NULL, &v->pool));
    alloc.commandPool = v->pool;
    OPEN(vkAllocateCommandBuffers(v->device, &alloc, commands));
    v->xfer = commands[0];
    for (int slot = 0; slot < SLOTS; slot++)
        v->slots[slot].cmd = commands[slot + 1];
    v->recording = -1;
    OPEN(vkCreateFence(v->device, &fence, NULL, &v->fence));
    /* The buffer at 0 is what a dispatch binds wherever its caller passes 0, so this is the
     * one buffer whose id is 0: whether it was made is asked of the table, not of the id. */
    make_buffer(v, DUMMY_BYTES, 0);
    if (!v->bufs[0].live) {
        teardown(v);
        return NULL;
    }
#undef OPEN
    return v;
}

void wq_destroy(WqVk *v) {
    clear_error();
    if (v)
        teardown(v);
}

/* The most of a buffer one binding covers: the device's own limit, less where that is 2^32 - 1
 * bytes, the most RADV says. A binding of exactly that many bytes over a buffer that is larger
 * still did not read right on the Radeon 8060S (a page codec decoded to nothing finite from a
 * payload of 4.6 GiB), and 256 bytes less did. So the range stops 256 under it, and wq_info says
 * so, that what a caller places past it is bound from nearer. */
static uint64_t bindable(const WqVk *v) {
    uint64_t most = v->props.limits.maxStorageBufferRange;
    return most == UINT32_MAX ? most - 256 : most;
}

int wq_info(WqVk *v, char *name, size_t cap, int *kind, uint64_t *max_shared, uint64_t *max_range) {
    clear_error();
    if (!v) {
        set_error("no device is open");
        return 0;
    }
    if (name && cap)
        snprintf(name, cap, "%s", v->props.deviceName);
    if (kind)
        *kind = device_score(v->props.deviceType);
    if (max_shared)
        *max_shared = v->props.limits.maxComputeSharedMemorySize;
    if (max_range)
        *max_range = bindable(v);
    return 1;
}

uint32_t wq_buffer(WqVk *v, uint64_t size, int device_local) {
    clear_error();
    if (!v) {
        set_error("no device is open");
        return 0;
    }
    if (!size) {
        set_error("a buffer needs at least one byte");
        return 0;
    }
    return make_buffer(v, size, device_local ? DEVICE_MEMORY : MAPPED);
}

void wq_free(WqVk *v, uint32_t buffer) {
    clear_error();
    Buf *b = live_buffer(v, buffer);
    if (!b)
        return;
    /* No batch runs without its buffers: one still recorded keeps this one, by name, until it
     * is recorded over, and the other batches and the one being recorded are left as they are. */
    b->dead = 1;
    if (!b->pins)
        destroy_buffer(v, b);
}

uint64_t wq_size(WqVk *v, uint32_t buffer) {
    Buf *b = live_buffer(v, buffer);
    return b ? b->size : 0;
}

void *wq_map(WqVk *v, uint32_t buffer) {
    Buf *b = live_buffer(v, buffer);
    return b ? b->map : NULL;
}

static void flush(WqVk *v, Buf *b, uint64_t offset, uint64_t size) {
    if (b->coherent)
        return;
    VkMappedMemoryRange range = {
        .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, .memory = b->memory, .offset = offset, .size = size};
    vkFlushMappedMemoryRanges(v->device, 1, &range);
}

static void invalidate(WqVk *v, Buf *b, uint64_t offset, uint64_t size) {
    if (b->coherent)
        return;
    VkMappedMemoryRange range = {
        .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, .memory = b->memory, .offset = offset, .size = size};
    vkInvalidateMappedMemoryRanges(v->device, 1, &range);
}

/* Run a command buffer and wait for it. */
static int run(WqVk *v, VkCommandBuffer commands) {
    TRY(vkResetFences(v->device, 1, &v->fence));
    VkSubmitInfo submit = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &commands};
    TRY(vkQueueSubmit(v->queue, 1, &submit, v->fence));
    VkResult waited = vkWaitForFences(v->device, 1, &v->fence, VK_TRUE, WAIT_NS);
    if (waited != VK_SUCCESS) {
        set_error("a submit did not finish in ten minutes: a shader that does not terminate?");
        return 0;
    }
    return 1;
}

/* Copy between a buffer in device memory and the host through the staging buffer, a staging
 * buffer's worth at a time. `writing` is 1 towards the buffer. */
static int through_staging(WqVk *v, uint32_t buffer, uint64_t offset, void *data, uint64_t size, int writing) {
    if (!v->staging && !(v->staging = make_buffer(v, STAGE_BYTES, STAGING)))
        return 0;
    Buf *stage = &v->bufs[v->staging];
    for (uint64_t done = 0; done < size;) {
        uint64_t chunk = size - done < STAGE_BYTES ? size - done : STAGE_BYTES;
        if (writing) {
            memcpy(stage->map, (const char *)data + done, chunk);
            flush(v, stage, 0, chunk);
        }
        VkBufferCopy copy = writing ? (VkBufferCopy){.srcOffset = 0, .dstOffset = offset + done, .size = chunk}
                                    : (VkBufferCopy){.srcOffset = offset + done, .dstOffset = 0, .size = chunk};
        TRY(vkBeginCommandBuffer(v->xfer, &(VkCommandBufferBeginInfo){.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}));
        vkCmdCopyBuffer(v->xfer, writing ? stage->handle : v->bufs[buffer].handle,
                        writing ? v->bufs[buffer].handle : stage->handle, 1, &copy);
        TRY(vkEndCommandBuffer(v->xfer));
        if (!run(v, v->xfer))
            return 0;
        if (!writing) {
            invalidate(v, stage, 0, chunk);
            memcpy((char *)data + done, stage->map, chunk);
        }
        done += chunk;
    }
    return 1;
}

static Buf *range_of(WqVk *v, uint32_t buffer, uint64_t offset, uint64_t size) {
    Buf *b = live_buffer(v, buffer);
    if (!b)
        return NULL;
    if (offset > b->size || size > b->size - offset) {
        set_error("bytes %llu to %llu lie outside buffer %u of %llu bytes", (unsigned long long)offset,
                  (unsigned long long)(offset + size), buffer, (unsigned long long)b->size);
        return NULL;
    }
    return b;
}

int wq_write(WqVk *v, uint32_t buffer, uint64_t offset, const void *data, uint64_t size) {
    clear_error();
    Buf *b = range_of(v, buffer, offset, size);
    if (!b)
        return 0;
    if (b->map) {
        memcpy((char *)b->map + offset, data, size);
        flush(v, b, offset, size);
        return 1;
    }
    return through_staging(v, buffer, offset, (void *)data, size, 1);
}

int wq_read(WqVk *v, uint32_t buffer, uint64_t offset, void *data, uint64_t size) {
    clear_error();
    Buf *b = range_of(v, buffer, offset, size);
    if (!b)
        return 0;
    if (b->map) {
        invalidate(v, b, offset, size);
        memcpy(data, (const char *)b->map + offset, size);
        return 1;
    }
    return through_staging(v, buffer, offset, data, size, 0);
}

int wq_flush(WqVk *v, uint32_t buffer, uint64_t offset, uint64_t size) {
    clear_error();
    Buf *b = range_of(v, buffer, offset, size);
    if (!b)
        return 0;
    if (!b->map) {
        set_error("buffer %u is in device memory, which the host reaches only through wq_write", buffer);
        return 0;
    }
    flush(v, b, offset, size);
    return 1;
}

uint32_t wq_pipeline(WqVk *v, const void *spirv, size_t bytes, uint32_t push_bytes) {
    clear_error();
    if (!v) {
        set_error("no device is open");
        return 0;
    }
    if (!spirv || bytes < 20 || bytes % 4) {
        set_error("SPIR-V is a count of 32-bit words");
        return 0;
    }
    if (push_bytes > WQ_PUSH_MAX || push_bytes % 4) {
        set_error("push constants take a multiple of four bytes, at most %d", WQ_PUSH_MAX);
        return 0;
    }
    VkShaderModuleCreateInfo module = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = bytes, .pCode = spirv};
    VkShaderModule shader;
    TRY(vkCreateShaderModule(v->device, &module, NULL, &shader));
    VkComputePipelineCreateInfo info = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                  .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                  .module = shader,
                  .pName = "main"},
        .layout = v->pipe_layout,
    };
    VkPipeline pipeline;
    VkResult built = vkCreateComputePipelines(v->device, VK_NULL_HANDLE, 1, &info, NULL, &pipeline);
    vkDestroyShaderModule(v->device, shader, NULL);
    if (built != VK_SUCCESS) {
        set_error("the SPIR-V does not build a compute pipeline over eight storage buffers and %u bytes of push constants",
                  push_bytes);
        return 0;
    }
    if (v->n_pipes == v->cap_pipes) {
        int cap = v->cap_pipes ? v->cap_pipes * 2 : 32;
        VkPipeline *pipes = realloc(v->pipes, (size_t)cap * sizeof *pipes);
        uint32_t *sizes = realloc(v->push_bytes, (size_t)cap * sizeof *sizes);
        if (!pipes || !sizes) {
            free(pipes ? pipes : NULL);
            vkDestroyPipeline(v->device, pipeline, NULL);
            set_error("out of memory");
            return 0;
        }
        v->pipes = pipes;
        v->push_bytes = sizes;
        v->cap_pipes = cap;
    }
    v->pipes[v->n_pipes] = pipeline;
    v->push_bytes[v->n_pipes] = push_bytes;
    return (uint32_t)v->n_pipes++ + 1;
}

static int new_pool(WqVk *v, int slot) {
    Slot *into = &v->slots[slot];
    if (into->n_pools == into->cap_pools) {
        int cap = into->cap_pools ? into->cap_pools * 2 : 4;
        VkDescriptorPool *grown = realloc(into->pools, (size_t)cap * sizeof *grown);
        if (!grown) {
            set_error("out of memory");
            return 0;
        }
        into->pools = grown;
        into->cap_pools = cap;
    }
    VkDescriptorPoolSize size = {.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = POOL_SETS * WQ_BINDINGS};
    VkDescriptorPoolCreateInfo info = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = POOL_SETS, .poolSizeCount = 1, .pPoolSizes = &size};
    TRY(vkCreateDescriptorPool(v->device, &info, NULL, &into->pools[into->n_pools]));
    into->n_pools++;
    into->sets_left = POOL_SETS;
    return 1;
}

/* The batch recorded in a slot is not run again: its buffers are no longer bound by it. */
static void forget_pins(WqVk *v, Slot *slot) {
    for (int i = 0; i < slot->n_pins; i++)
        unpin(v, slot->pins[i]);
    slot->n_pins = 0;
}

static int pin(Slot *slot, uint32_t buffer) {
    if (slot->n_pins == slot->cap_pins) {
        int cap = slot->cap_pins ? slot->cap_pins * 2 : 64;
        uint32_t *grown = realloc(slot->pins, (size_t)cap * sizeof *grown);
        if (!grown) {
            set_error("out of memory");
            return 0;
        }
        slot->pins = grown;
        slot->cap_pins = cap;
    }
    slot->pins[slot->n_pins++] = buffer;
    return 1;
}

int wq_begin(WqVk *v, int slot) {
    clear_error();
    if (!v) {
        set_error("no device is open");
        return 0;
    }
    if (slot < 0 || slot >= SLOTS) {
        set_error("there is no slot %d: a batch is recorded in slot 0 to %d", slot, SLOTS - 1);
        return 0;
    }
    if (v->recording >= 0) {
        set_error("a batch is already being recorded, in slot %d", v->recording);
        return 0;
    }
    Slot *into = &v->slots[slot];
    /* The batch recorded in this slot before is not run again: the buffers it bound are let go,
     * and its sets are free, as its command buffer is reset below and no batch elsewhere binds
     * them. */
    forget_pins(v, into);
    for (int i = 0; i < into->n_pools; i++)
        TRY(vkResetDescriptorPool(v->device, into->pools[i], 0));
    into->sets_left = into->n_pools ? POOL_SETS : 0;
    TRY(vkResetCommandBuffer(into->cmd, 0));
    TRY(vkBeginCommandBuffer(into->cmd, &(VkCommandBufferBeginInfo){.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}));
    v->recording = slot;
    into->recorded = 0;
    into->dispatches = 0;
    return 1;
}

static int dispatch(
    WqVk *v,
    int ordered,  /* 0: alongside the dispatch before it, which nothing of this one reads */
    uint32_t pipeline,
    const uint32_t *buffers,
    const uint64_t *offsets,
    const void *push,
    uint32_t push_bytes,
    uint32_t x,
    uint32_t y,
    uint32_t z) {
    clear_error();
    if (!v || v->recording < 0) {
        set_error("wq_dispatch needs a batch started with wq_begin");
        return 0;
    }
    Slot *into = &v->slots[v->recording];
    VkCommandBuffer cmd = into->cmd;
    if (!pipeline || pipeline > (uint32_t)v->n_pipes) {
        set_error("there is no pipeline %u", pipeline);
        return 0;
    }
    uint32_t p = pipeline - 1;
    if (push_bytes != v->push_bytes[p] || (push_bytes && !push)) {
        set_error("pipeline %u takes %u bytes of push constants, not %u", pipeline, v->push_bytes[p], push_bytes);
        return 0;
    }
    if (!x || !y || !z) {
        set_error("a dispatch needs a workgroup in every dimension");
        return 0;
    }
    if (!into->sets_left && !new_pool(v, v->recording))
        return 0;
    VkDescriptorSetAllocateInfo alloc = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = into->pools[into->n_pools - 1],
        .descriptorSetCount = 1,
        .pSetLayouts = &v->set_layout,
    };
    VkDescriptorSet set;
    TRY(vkAllocateDescriptorSets(v->device, &alloc, &set));
    into->sets_left--;
    /* Every binding is written, the ones its caller left out too: a shader may read only what
     * it declares, but an unbound slot is a validation error and a crash on some drivers. */
    VkDescriptorBufferInfo infos[WQ_BINDINGS];
    VkWriteDescriptorSet writes[WQ_BINDINGS];
    for (int i = 0; i < WQ_BINDINGS; i++) {
        Buf *b = &v->bufs[0];
        uint64_t at = 0;
        if (buffers && buffers[i]) {
            b = live_buffer(v, buffers[i]);
            if (!b)
                return 0;
            at = offsets ? offsets[i] : 0;
            if (at >= b->size) {
                set_error("offset %llu lies outside buffer %u of %llu bytes", (unsigned long long)at, buffers[i],
                          (unsigned long long)b->size);
                return 0;
            }
        }
        /* A device binds no more than maxStorageBufferRange of a buffer at once. A payload past
         * that is read a tensor at a time, each from where it lies: the range stops at the limit
         * rather than at the end of the buffer, and what is bound still covers the tensor. */
        uint64_t range = b->size - at;
        if (range > bindable(v))
            range = bindable(v);
        infos[i] = (VkDescriptorBufferInfo){.buffer = b->handle, .offset = at, .range = range};
        writes[i] = (VkWriteDescriptorSet){
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = set,
            .dstBinding = (uint32_t)i,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = 1,
            .pBufferInfo = &infos[i],
        };
    }
    /* Every buffer is there: the batch being recorded holds them from here. */
    for (int i = 0; i < WQ_BINDINGS; i++) {
        if (buffers && buffers[i]) {
            if (!pin(into, buffers[i]))
                return 0;
            v->bufs[buffers[i]].pins++;
        }
    }
    /* What the dispatches before wrote must be visible to this one. Dispatches execute in the
     * order they were recorded, but Vulkan leaves their memory to the caller: on the software
     * device a chain runs without this, and on RADV every dispatch read the values from
     * before the batch. The barrier waits for what was written and not for what was only
     * read: the dispatches are in order on the queue, so a read before it has ended before a
     * write after it begins, and waiting for the reads as well made a step slower.
     * One the caller knows to need nothing from before it is left to run alongside what was
     * recorded before it: the next ordered dispatch waits for all of them. */
    if (ordered && into->dispatches) {
        VkMemoryBarrier barrier = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        };
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier,
                             0, NULL, 0, NULL);
    }
    vkUpdateDescriptorSets(v->device, WQ_BINDINGS, writes, 0, NULL);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, v->pipes[p]);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, v->pipe_layout, 0, 1, &set, 0, NULL);
    if (push_bytes)
        vkCmdPushConstants(cmd, v->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes, push);
    vkCmdDispatch(cmd, x, y, z);
    into->dispatches++;
    return 1;
}

int wq_dispatch(WqVk *v, uint32_t pipeline, const uint32_t *buffers, const uint64_t *offsets, const void *push,
                 uint32_t push_bytes, uint32_t x, uint32_t y, uint32_t z) {
    return dispatch(v, 1, pipeline, buffers, offsets, push, push_bytes, x, y, z);
}

int wq_dispatch_independent(WqVk *v, uint32_t pipeline, const uint32_t *buffers, const uint64_t *offsets, const void *push,
                            uint32_t push_bytes, uint32_t x, uint32_t y, uint32_t z) {
    return dispatch(v, 0, pipeline, buffers, offsets, push, push_bytes, x, y, z);
}

int wq_submit(WqVk *v) {
    clear_error();
    if (!v || v->recording < 0) {
        set_error("wq_submit needs a batch started with wq_begin");
        return 0;
    }
    Slot *into = &v->slots[v->recording];
    TRY(vkEndCommandBuffer(into->cmd));
    v->recording = -1;
    into->recorded = 1;
    return run(v, into->cmd);
}

int wq_replay(WqVk *v, int slot) {
    clear_error();
    if (!v) {
        set_error("no device is open");
        return 0;
    }
    if (slot < 0 || slot >= SLOTS) {
        set_error("there is no slot %d", slot);
        return 0;
    }
    if (!v->slots[slot].recorded) {
        set_error("there is no recorded batch in slot %d to run again", slot);
        return 0;
    }
    return run(v, v->slots[slot].cmd);
}

uint32_t wq_batch_length(WqVk *v, int slot) {
    if (!v || slot < 0 || slot >= SLOTS)
        return 0;
    return v->slots[slot].recorded ? v->slots[slot].dispatches : 0;
}
