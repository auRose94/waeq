/* waeq_vk.c: the compute host of waeq's shaders. The interface is in waeq_vk.h.
 *
 * One queue, one command buffer a stretch of a batch, one fence for the copies, and one timeline
 * semaphore a queued stretch tells one more of when it has ended. An ordinary submit waits, so
 * after it nothing is in flight: a buffer is freed, a descriptor pool reset and a buffer written
 * only when the queue is idle. `wq_submit_later` queues a stretch and goes on, and a stretch
 * queued waits on the counter for everything queued before it, so the device runs the stretches
 * of a slot in the order they were queued and one reads what the one before it wrote. The rules
 * that keep the rest of the host true while something is in flight, what each call waits for:
 *   wq_submit     waits for everything queued on the device, its batch among it;
 *   wq_read       waits for everything queued: it would read what a queued stretch is writing,
 *                 and the copy through the staging buffer would race it;
 *   wq_write      the same, word for word, whichever way the buffer lies;
 *   wq_begin      waits for what its own slot queued, whose command buffers it resets, whose
 *                 pools it empties and whose pins it lets go;
 *   wq_replay     waits for what its slot queued, for a command buffer may be submitted again
 *                 only when the device is done with it, then queues its stretches in order and
 *                 waits for the last of them;
 * and where WQ_VK_ASK says a number of microseconds, each of these asks the counter for that long
 * before it sleeps: the end is known the sooner, and at the price of the waiting thread's time;
 *   wq_flush      waits not at all: it makes bytes the host wrote the device's, which is right
 *                 however the queue stands;
 *   wq_free       waits not at all: the pins hold a buffer a queued stretch binds, as one a
 *                 recorded batch binds, and the last pin only falls in wq_begin, which has
 *                 waited for its slot by then.
 * The sets of the dispatches are kept: a dispatch whose eight bindings were given before is
 * given its set again out of a table of the slot, in pools a begin leaves alone. A set is kept
 * for bindings the second time they are given and not the first, for a stream records its token
 * again and again and the experts it reads lie somewhere else every time. A buffer made or freed
 * empties every table, that a set may never say a buffer's id of another buffer's bytes than the
 * one it was made for; the pools of an emptied table go at the next begin of their slot, which
 * has waited by then for all that bound their sets.
 * Where the device has no timeline semaphores, the host has none of this: every submit queues
 * and waits as it did, and wq_submit_later is refused.
 */
#define _POSIX_C_SOURCE 199309L /* clock_gettime, for the wait that asks */
#include "waeq_vk.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <vulkan/vulkan.h>

#define POOL_SETS 1024
/* Recorded batches kept at once: one is run again while another is being recorded. */
#define SLOTS 8
#define DUMMY_BYTES 16
#define STAGE_BYTES ((uint64_t)32 << 20)
/* A submit that has not finished in this time is a shader that does not terminate. */
#define WAIT_NS ((uint64_t)600 << 30)

/* The command buffers a slot's batch may have queued at once and not waited for. A stretch more
 * than the ring holds waits for the oldest, that its command buffer may be used again. */
#define LANES 4

/* One recorded batch: the stretches a submit has ended and the command buffers of the ring they
 * were recorded into, `head` the first of the batch and `used` how many of the ring hold one;
 * the descriptor pools its dispatches were given; and the buffers its dispatches bind, a
 * dispatch a entry. `cur` is the lane being recorded into now, -1 once a submit ended what there
 * was and before anything is recorded of the next stretch; `in_flight` is the counter's value
 * the last stretch queued of this slot tells, 0 while none is queued. */
typedef struct Slot {
    VkCommandBuffer lanes[LANES];
    int head, used, cur;
    uint64_t in_flight;
    VkDescriptorPool *pools;
    int n_pools, cap_pools;
    uint32_t sets_left; /* free sets in the last pool */
    int recorded;
    uint32_t dispatches;
    uint32_t *pins; /* the ids of the buffers its dispatches bind */
    int n_pins, cap_pins;
    VkDescriptorPool *kept; /* the pools the kept sets come from, a begin leaving them alone */
    int n_kept, cap_kept;
    uint32_t kept_sets_left; /* free sets in the last of them */
    VkDescriptorPool *retired; /* the pools of a table emptied, that go at the next begin */
    int n_retired, cap_retired;
    struct Cache *cache; /* the bindings a dispatch was given more than once, and the set made for them */
    uint64_t *seen; /* the hash of the bindings a dispatch was given once, that the second time be known */
    uint32_t age; /* the table's age: an entry is someone's while it says it, a hash seen while it was stamped with it */
    int n_cache;
} Slot;

/* The most the table of a slot holds. A token under a stream asks for some two thousand
 * bindings, about half of them the same from token to token: kept on the second asking, they are
 * a third of the table and their search short. A table that fills is emptied, and fills again
 * from what is asked of it next. */
#define CACHE_SETS (1 << 12)

typedef struct Cache {
    uint64_t hash; /* of the eight pairs, to ask the table by */
    uint32_t ids[WQ_BINDINGS];
    uint64_t offsets[WQ_BINDINGS];
    VkDescriptorSet set;
    uint32_t age;
} Cache;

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
static void forget_sets(WqVk *v);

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
    VkSemaphore timeline; /* a queued stretch waits it at the counter and tells one more of it */
    uint64_t at;          /* the counter's value: everything queued on the device has reached it */
    uint64_t waited;      /* the most the host has asked the counter for, and got */
    int timeline_ok;      /* the device has timeline semaphores, and a later submit wants one */
    uint64_t ask_ns;       /* how long a wait asks the counter before it sleeps: WQ_VK_ASK in microseconds */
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
    /* The instance says of itself a version, and the loader gives a device of it the calls that
     * version's core holds: at 1.1, the counter's calls of a 1.2 core stay out of reach even
     * where the extension that had them first was asked for, and the host crashed calling into
     * nothing. An instance of a version no device knows is still made, and a device is still
     * asked for no more than it has. */
    VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
                             .pEngineName = "waeq",
                             .apiVersion = VK_API_VERSION_1_2};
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
        for (int slot = 0; slot < SLOTS; slot++) {
            for (int i = 0; i < v->slots[slot].n_pools; i++)
                vkDestroyDescriptorPool(v->device, v->slots[slot].pools[i], NULL);
            for (int i = 0; i < v->slots[slot].n_kept; i++)
                vkDestroyDescriptorPool(v->device, v->slots[slot].kept[i], NULL);
            for (int i = 0; i < v->slots[slot].n_retired; i++)
                vkDestroyDescriptorPool(v->device, v->slots[slot].retired[i], NULL);
            free(v->slots[slot].cache);
            free(v->slots[slot].seen);
        }
        for (int i = 0; i < v->n_pipes; i++)
            vkDestroyPipeline(v->device, v->pipes[i], NULL);
        vkDestroyPipelineLayout(v->device, v->pipe_layout, NULL);
        vkDestroyDescriptorSetLayout(v->device, v->set_layout, NULL);
        vkDestroyFence(v->device, v->fence, NULL);
        vkDestroySemaphore(v->device, v->timeline, NULL);
        vkDestroyCommandPool(v->device, v->pool, NULL);
        vkDestroyDevice(v->device, NULL);
    }
    if (v->instance)
        vkDestroyInstance(v->instance, NULL);
    free(v->bufs);
    for (int slot = 0; slot < SLOTS; slot++) {
        free(v->slots[slot].pools);
        free(v->slots[slot].pins);
        free(v->slots[slot].kept);
        free(v->slots[slot].retired);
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
 * `equations` reads the whole archive from one, and takes the same under either. */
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
    const uint32_t(*passes)[2] =
        want == DEVICE_MEMORY ? own : want == STAGING ? staging
        : v->props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? shared : mapped;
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
    forget_sets(v);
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
    /* A later submit asks the counter how far the device has come, and it is set when the device
     * opens where the device has it: without it, every submit queues and waits as it did. An
     * unknown feature the device does not know of comes back false, and none is asked of it.
     * The extension goes with the feature, for the host's calls to ask the counter are the
     * extension's to give on a device of Vulkan under 1.2, and where it was not asked for, the
     * call behind them is nothing at all. */
    VkPhysicalDeviceTimelineSemaphoreFeatures timeline_features = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES, .timelineSemaphore = VK_TRUE};
    VkPhysicalDeviceFeatures2 features = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &timeline_features};
    vkGetPhysicalDeviceFeatures2(v->physical, &features);
    v->timeline_ok = timeline_features.timelineSemaphore;
    const char *ask = getenv("WQ_VK_ASK");
    v->ask_ns = ask && *ask ? strtoull(ask, NULL, 10) * 1000ull : 0;
    const char *timeline_extension = "VK_KHR_timeline_semaphore";
    VkDeviceCreateInfo device = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = v->timeline_ok ? &features : NULL,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &queue,
        .enabledExtensionCount = v->timeline_ok ? 1u : 0u,
        .ppEnabledExtensionNames = v->timeline_ok ? &timeline_extension : NULL,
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
        .commandBufferCount = SLOTS * LANES + 1,
    };
    VkCommandBuffer commands[SLOTS * LANES + 1];
    VkFenceCreateInfo fence = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    OPEN(vkCreateDescriptorSetLayout(v->device, &set_layout, NULL, &v->set_layout));
    OPEN(vkCreatePipelineLayout(v->device, &pipe_layout, NULL, &v->pipe_layout));
    OPEN(vkCreateCommandPool(v->device, &pool, NULL, &v->pool));
    alloc.commandPool = v->pool;
    OPEN(vkAllocateCommandBuffers(v->device, &alloc, commands));
    v->xfer = commands[0];
    for (int slot = 0; slot < SLOTS; slot++)
        for (int lane = 0; lane < LANES; lane++)
            v->slots[slot].lanes[lane] = commands[slot * LANES + lane + 1];
    v->recording = -1;
    for (int slot = 0; slot < SLOTS; slot++)
        v->slots[slot].cur = -1;
    OPEN(vkCreateFence(v->device, &fence, NULL, &v->fence));
    if (v->timeline_ok) {
        VkSemaphoreTypeCreateInfo kind = {
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
            .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
            .initialValue = 0,
        };
        VkSemaphoreCreateInfo info = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, .pNext = &kind};
        OPEN(vkCreateSemaphore(v->device, &info, NULL, &v->timeline));
    }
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
     * is recorded over, and the other batches and the one being recorded are left as they are.
     * A stretch queued on the device binds it as a recorded batch does, and the last pin only
     * falls in wq_begin, which has waited for its slot by then, so nothing waits here. */
    b->dead = 1;
    if (!b->pins)
        destroy_buffer(v, b);
    forget_sets(v);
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

/* Queue an ended command buffer of `slot` and go on. It waits on the counter for everything
 * queued on the device before it and tells the counter one more when it has ended: whatever
 * order the host queued in, the device runs the stretches in it, and one reads what the one
 * before it wrote. Nothing waits here; the counter says how far the device has come. */
static int queue(WqVk *v, Slot *slot, VkCommandBuffer commands) {
    VkPipelineStageFlags stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    uint64_t wait = v->at, at = v->at + 1;
    VkTimelineSemaphoreSubmitInfo times = {
        .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
        .waitSemaphoreValueCount = wait ? 1u : 0u,
        .pWaitSemaphoreValues = &wait,
        .signalSemaphoreValueCount = 1,
        .pSignalSemaphoreValues = &at,
    };
    VkSubmitInfo submit = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .pNext = &times,
        .waitSemaphoreCount = wait ? 1u : 0u,
        .pWaitSemaphores = wait ? &v->timeline : NULL,
        .pWaitDstStageMask = wait ? &stage : NULL,
        .commandBufferCount = 1,
        .pCommandBuffers = &commands,
        .signalSemaphoreCount = 1,
        .pSignalSemaphores = &v->timeline,
    };
    TRY(vkQueueSubmit(v->queue, 1, &submit, NULL));
    v->at = at;
    slot->in_flight = at;
    return 1;
}

/* Wait until the counter has come to `value`: asking it for as long as `ask_ns` says before the
 * sleep by which the device's end wakes the host. An asking wait knows the end the sooner, and
 * the core that asks is not let down into a state it is slow to come out of; at the price of its
 * time while the device runs, which is why nothing is asked unless WQ_VK_ASK says so. */
static int awaited(WqVk *v, uint64_t value) {
    if (v->ask_ns) {
        struct timespec began, now;
        clock_gettime(CLOCK_MONOTONIC, &began);
        for (;;) {
            uint64_t at;
            if (vkGetSemaphoreCounterValue(v->device, v->timeline, &at) == VK_SUCCESS && at >= value) {
                v->waited = value;
                return 1;
            }
            clock_gettime(CLOCK_MONOTONIC, &now);
            if ((uint64_t)(now.tv_sec - began.tv_sec) * 1000000000ull + (uint64_t)now.tv_nsec - (uint64_t)began.tv_nsec >= v->ask_ns)
                break;
        }
    }
    VkSemaphoreWaitInfo wait_info = {
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
        .semaphoreCount = 1,
        .pSemaphores = &v->timeline,
        .pValues = &value,
    };
    VkResult waited = vkWaitSemaphores(v->device, &wait_info, WAIT_NS);
    if (waited != VK_SUCCESS) {
        set_error("a queued submit did not finish in ten minutes: a shader that does not terminate?");
        return 0;
    }
    v->waited = value;
    return 1;
}

/* Wait until the device has ended everything queued of `slot`, whose command buffers may then be
 * reset and begun again, whose pools may be emptied and whose pins let go. A value of the
 * counter covers every stretch queued before it, so this is the slot's own wait and no more. */
static int drain_slot(WqVk *v, Slot *slot) {
    return slot->in_flight <= v->waited ? 1 : awaited(v, slot->in_flight);
}

/* Wait until the device has ended everything queued on it at all. */
static int drain(WqVk *v) {
    return v->at <= v->waited ? 1 : awaited(v, v->at);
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
    /* Everything queued ends first: the bytes go where a queued stretch may be reading or
     * writing, and one through the staging buffer would race it on the queue. */
    if (!drain(v))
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
    /* Everything queued ends first, and what the device wrote is the host's to read. */
    if (!drain(v))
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
    /* Nothing is waited for here: the flush makes bytes the host wrote the device's, which is
     * right however the queue stands. */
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

/* A pool for the sets the table keeps: what a begin leaves alone, that bindings given again ask
 * for their set over the cuts that record them. */
static int new_kept_pool(WqVk *v, Slot *into) {
    if (into->n_kept == into->cap_kept) {
        int cap = into->cap_kept ? into->cap_kept * 2 : 4;
        VkDescriptorPool *grown = realloc(into->kept, (size_t)cap * sizeof *grown);
        if (!grown) {
            set_error("out of memory");
            return 0;
        }
        into->kept = grown;
        into->cap_kept = cap;
    }
    VkDescriptorPoolSize size = {.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = POOL_SETS * WQ_BINDINGS};
    VkDescriptorPoolCreateInfo info = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = POOL_SETS, .poolSizeCount = 1, .pPoolSizes = &size};
    TRY(vkCreateDescriptorPool(v->device, &info, NULL, &into->kept[into->n_kept]));
    into->n_kept++;
    into->kept_sets_left = POOL_SETS;
    return 1;
}

/* The table of a slot, made the first time a dispatch of it asks. Fresh memory is the first age:
 * no entry says it, and no hash was stamped with it. */
static int new_cache(Slot *into) {
    if (into->cache)
        return 1;
    struct Cache *cache = calloc(CACHE_SETS, sizeof(Cache));
    uint64_t *seen = calloc(CACHE_SETS, sizeof *seen);
    if (!cache || !seen) {
        free(cache);
        free(seen);
        set_error("out of memory");
        return 0;
    }
    into->cache = cache;
    into->seen = seen;
    into->age = 1;
    return 1;
}

/* The pools a slot's kept sets were made in are asked for none again: what was recorded before
 * may still bind their sets, so they stand until the slot's next begin, which has waited for it. */
static int retire_kept(Slot *into) {
    if (into->n_retired + into->n_kept > into->cap_retired) {
        int cap = into->cap_retired ? into->cap_retired : 4;
        while (cap < into->n_retired + into->n_kept)
            cap *= 2;
        VkDescriptorPool *grown = realloc(into->retired, (size_t)cap * sizeof *grown);
        if (!grown) {
            set_error("out of memory");
            return 0;
        }
        into->retired = grown;
        into->cap_retired = cap;
    }
    for (int i = 0; i < into->n_kept; i++)
        into->retired[into->n_retired++] = into->kept[i];
    into->n_kept = 0;
    into->kept_sets_left = 0;
    return 1;
}

/* A slot's table is emptied: no entry is anyone's, and no hash was seen; the pools its sets were
 * made in are retired. Nothing recorded from here binds one of their sets, and what was recorded
 * before is run or dropped by the slot's next begin, where they go. The age is counted up to the
 * end of its word and begun again over a table of fresh memory, where no entry says any age. */
static int empty_cache(Slot *into) {
    if (!retire_kept(into))
        return 0;
    into->n_cache = 0;
    if (into->cache && into->age == 0xFFFFFFFFu) {
        memset(into->cache, 0, CACHE_SETS * sizeof(Cache));
        into->age = 0;
    }
    into->age++;
    return 1;
}

/* The eight pairs of a dispatch, hashed to ask the table by. */
static uint64_t hash_of(const uint32_t *ids, const uint64_t *offsets) {
    uint64_t hash = 1469598103934665603ull;
    unsigned char const *bytes = (unsigned char const *)ids;
    for (size_t at = 0; at < sizeof(uint32_t[WQ_BINDINGS]); at++)
        hash = (hash ^ bytes[at]) * 1099511628211ull;
    bytes = (unsigned char const *)offsets;
    for (size_t at = 0; at < sizeof(uint64_t[WQ_BINDINGS]); at++)
        hash = (hash ^ bytes[at]) * 1099511628211ull;
    return hash;
}

/* The set the bindings were given before and kept for, or none. An entry that is no one's ends
 * the search: nothing is taken out of the table but everything at once. */
static VkDescriptorSet cached_set(Slot *into, uint64_t hash, const uint32_t *ids, const uint64_t *offsets) {
    for (uint32_t at = (uint32_t)hash & (CACHE_SETS - 1u); into->cache[at].age == into->age; at = (at + 1u) & (CACHE_SETS - 1u)) {
        Cache *entry = &into->cache[at];
        if (entry->hash == hash && !memcmp(entry->ids, ids, sizeof entry->ids) &&
            !memcmp(entry->offsets, offsets, sizeof entry->offsets))
            return entry->set;
    }
    return VK_NULL_HANDLE;
}

/* Whether the bindings were given before once, asked by the top of their hash in a table of its
 * own: one hash stands in a place for whatever was seen there before, and bindings seen once and
 * then passed over make their set another time. */
static int seen_before(Slot *into, uint64_t hash) {
    uint64_t stamped = hash ^ ((uint64_t)into->age << 32);
    uint64_t at = (hash >> 20) & (CACHE_SETS - 1u);
    if (into->seen[at] == stamped)
        return 1;
    into->seen[at] = stamped;
    return 0;
}

/* A set for the bindings: the one kept for them, where there is one; else one made now, kept for
 * them where they were given before once, out of a pool a begin leaves alone; else one out of the
 * pools a begin resets, as every dispatch's was before there was a table. A dispatch that binds
 * no buffer is never kept. */
static VkDescriptorSet descriptor_set(WqVk *v, Slot *into, int bound, const uint32_t *ids, const uint64_t *offsets,
                                      VkDescriptorBufferInfo *infos) {
    uint64_t hash = 0;
    int keep = 0;
    if (bound) {
        if (into->n_cache == CACHE_SETS && !empty_cache(into))
            return VK_NULL_HANDLE;
        if (!new_cache(into))
            return VK_NULL_HANDLE;
        hash = hash_of(ids, offsets);
        VkDescriptorSet again;
        if ((again = cached_set(into, hash, ids, offsets)) != VK_NULL_HANDLE)
            return again; /* the bindings were given before, and their set says it all again */
        keep = seen_before(into, hash);
    }
    VkDescriptorPool pool;
    if (keep) {
        if (!into->kept_sets_left && !new_kept_pool(v, into))
            return VK_NULL_HANDLE;
        pool = into->kept[into->n_kept - 1];
        into->kept_sets_left--;
    } else {
        if (!into->sets_left && !new_pool(v, v->recording))
            return VK_NULL_HANDLE;
        pool = into->pools[into->n_pools - 1];
        into->sets_left--;
    }
    VkDescriptorSet set;
    VkDescriptorSetAllocateInfo alloc = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = pool,
        .descriptorSetCount = 1,
        .pSetLayouts = &v->set_layout,
    };
    TRY(vkAllocateDescriptorSets(v->device, &alloc, &set));
    if (keep) {
        uint32_t at = (uint32_t)hash & (CACHE_SETS - 1u);
        while (into->cache[at].age == into->age)
            at = (at + 1u) & (CACHE_SETS - 1u);
        into->cache[at] = (Cache){.hash = hash, .set = set, .age = into->age};
        memcpy(into->cache[at].ids, ids, sizeof into->cache[at].ids);
        memcpy(into->cache[at].offsets, offsets, sizeof into->cache[at].offsets);
        into->n_cache++;
    }
    VkWriteDescriptorSet writes[WQ_BINDINGS];
    for (int i = 0; i < WQ_BINDINGS; i++)
        writes[i] = (VkWriteDescriptorSet){
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = set,
            .dstBinding = (uint32_t)i,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = 1,
            .pBufferInfo = &infos[i],
        };
    vkUpdateDescriptorSets(v->device, WQ_BINDINGS, writes, 0, NULL);
    return set;
}

/* A buffer was made or freed: its id may come again as another buffer's, whose bytes the sets
 * the tables hold would read. Every table is emptied, and the pools of their sets go at the next
 * begin of each: the first dispatches after ask the tables for nothing and make their sets anew. */
static void forget_sets(WqVk *v) {
    for (int slot = 0; slot < SLOTS; slot++)
        empty_cache(&v->slots[slot]);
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
    /* The slot that is recording may be begun again: a later submit leaves it recording, and the
     * batch goes on from cut to cut of a stream, a begin at each. What was recorded of it and not
     * submitted is dropped, as any batch recorded in the slot before is. Another slot may not be
     * begun, one batch being recorded at a time as it was. */
    if (v->recording >= 0 && v->recording != slot) {
        set_error("a batch is already being recorded, in slot %d", v->recording);
        return 0;
    }
    Slot *into = &v->slots[slot];
    /* What the slot has queued on the device ends before its own things are reset: a command
     * buffer may be reset only when the device is done with it, and the sets and buffers of a
     * queued stretch stay until then. What another slot has queued is none of this slot's. */
    if (!drain_slot(v, into))
        return 0;
    /* The batch recorded in this slot before is not run again: the buffers it bound are let go,
     * and its sets are free, as its command buffer is reset below and no batch elsewhere binds
     * them. */
    forget_pins(v, into);
    /* the pools of a table emptied since the last begin: nothing binds their sets now */
    for (int i = 0; i < into->n_retired; i++)
        vkDestroyDescriptorPool(v->device, into->retired[i], NULL);
    into->n_retired = 0;
    for (int i = 0; i < into->n_pools; i++)
        TRY(vkResetDescriptorPool(v->device, into->pools[i], 0));
    into->sets_left = into->n_pools ? POOL_SETS : 0;
    into->head = 0;
    into->used = 1;
    into->cur = 0;
    into->in_flight = 0;
    TRY(vkResetCommandBuffer(into->lanes[0], 0));
    TRY(vkBeginCommandBuffer(into->lanes[0], &(VkCommandBufferBeginInfo){.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}));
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
    if (into->cur < 0) {
        /* The last submit ended what this was recording into and queued it: the batch goes on in
         * the next command buffer of the ring, and once the ring has come round, the oldest is
         * waited for, that its command buffer may be reset and begun again. */
        if (into->used == LANES) {
            if (!drain_slot(v, into))
                return 0;
            into->head = (into->head + 1) % LANES;
        } else
            into->used++;
        into->cur = (into->head + into->used - 1) % LANES;
        TRY(vkResetCommandBuffer(into->lanes[into->cur], 0));
        TRY(vkBeginCommandBuffer(into->lanes[into->cur], &(VkCommandBufferBeginInfo){.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}));
    }
    VkCommandBuffer cmd = into->lanes[into->cur];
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
    VkDescriptorBufferInfo infos[WQ_BINDINGS];
    uint32_t ids[WQ_BINDINGS] = {0};
    uint64_t ats[WQ_BINDINGS] = {0};
    int bound = 0;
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
            ids[i] = buffers[i];
            ats[i] = at;
            bound++;
        }
        /* A device binds no more than maxStorageBufferRange of a buffer at once. A payload past
         * that is read a tensor at a time, each from where it lies: the range stops at the limit
         * rather than at the end of the buffer, and what is bound still covers the tensor. */
        uint64_t range = b->size - at;
        if (range > bindable(v))
            range = bindable(v);
        infos[i] = (VkDescriptorBufferInfo){.buffer = b->handle, .offset = at, .range = range};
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
    /* Every binding is said by the set, the ones the caller left out too: a shader may read only
     * what it declares, but an unbound slot is a validation error and a crash on some drivers.
     * The set was written where it was made, and the bindings a set says are the eight pairs it
     * was made for, so the one the cache holds says what this dispatch would have it say. */
    VkDescriptorSet set = descriptor_set(v, into, bound, ids, ats, infos);
    if (!set)
        return 0;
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
    int lane = into->cur;
    if (lane >= 0) {
        TRY(vkEndCommandBuffer(into->lanes[lane]));
        into->cur = -1;
    }
    /* The batch ends here, and nothing of it is being recorded: what a later submit queued
     * before waits for the ordinary submit no less, the counter asked for everything queued on
     * the device, this batch among it. A later submit ends nothing, for the batch goes on, and
     * the recording of its slot stands. */
    v->recording = -1;
    into->recorded = 1;
    if (lane < 0)
        return drain(v);
    /* Where the device has no counter, the stretch is queued and waited for as every submit
     * was. Where it has one, the stretch is queued and the wait is asked of the counter. */
    if (!v->timeline_ok)
        return run(v, into->lanes[lane]);
    if (!queue(v, into, into->lanes[lane]))
        return 0;
    return drain(v);
}

/* End the stretch being recorded and queue it, and go on: the device runs it while the host
 * records what follows of the batch, into another command buffer of the same slot begun when a
 * dispatch wants it. Nothing waits here; the next ordinary submit, read, or write does. */
int wq_submit_later(WqVk *v) {
    clear_error();
    if (!v || v->recording < 0) {
        set_error("wq_submit_later needs a batch started with wq_begin");
        return 0;
    }
    if (!v->timeline_ok) {
        set_error("wq_submit_later needs timeline semaphores, which this device has not");
        return 0;
    }
    Slot *into = &v->slots[v->recording];
    if (into->cur < 0)
        return 1; /* nothing has been recorded since the last submit: nothing to queue */
    int lane = into->cur;
    TRY(vkEndCommandBuffer(into->lanes[lane]));
    into->cur = -1;
    into->recorded = 1;
    return queue(v, into, into->lanes[lane]);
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
    Slot *into = &v->slots[slot];
    if (!into->recorded) {
        set_error("there is no recorded batch in slot %d to run again", slot);
        return 0;
    }
    if (v->recording == slot && into->cur >= 0) {
        set_error("the batch in slot %d is still being recorded: end it with a submit before it is run again", slot);
        return 0;
    }
    /* Where the device has no counter, the batch of a slot is one command buffer, queued and
     * waited for as it was. */
    if (!v->timeline_ok)
        return run(v, into->lanes[into->head]);
    /* The stretches are submitted again only when the device is done with the ones queued, and
     * they are queued in the order they were recorded, that they run in it. */
    if (!drain_slot(v, into))
        return 0;
    for (int k = 0; k < into->used; k++)
        if (!queue(v, into, into->lanes[(into->head + k) % LANES]))
            return 0;
    return drain(v);
}

uint32_t wq_batch_length(WqVk *v, int slot) {
    if (!v || slot < 0 || slot >= SLOTS)
        return 0;
    return v->slots[slot].recorded ? v->slots[slot].dispatches : 0;
}

/* SCRATCH INSTRUMENT, to be taken out before any commit: how many stretches were queued on the
 * device and how many have ended, read off the counter without waiting. */
int wq_progress(WqVk *v, uint64_t *queued, uint64_t *done) {
    if (!v || !v->timeline_ok)
        return 0;
    *queued = v->at;
    return vkGetSemaphoreCounterValue(v->device, v->timeline, done) == VK_SUCCESS;
}

/* SCRATCH INSTRUMENT: wait, asking the counter, until it is no longer `last`, and say when. */
int wq_await_progress(WqVk *v, uint64_t last, uint64_t *done, uint64_t *when_ns) {
    if (!v || !v->timeline_ok)
        return 0;
    for (;;) {
        uint64_t value;
        if (vkGetSemaphoreCounterValue(v->device, v->timeline, &value) != VK_SUCCESS)
            return 0;
        if (value != last) {
            struct timespec at;
            clock_gettime(CLOCK_MONOTONIC, &at);
            *done = value;
            *when_ns = (uint64_t)at.tv_sec * 1000000000ull + (uint64_t)at.tv_nsec;
            return 1;
        }
    }
}
