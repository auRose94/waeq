/* waeq_vk.h: the compute host of waeq's shaders.
 *
 * Enough Vulkan to make buffers, run SPIR-V compute shaders and read results back. The
 * shaders themselves, what the buffers hold and the order of the dispatches all live above
 * this file; nothing here knows of waeq.
 *
 * A pipeline is a SPIR-V compute module whose descriptors are eight storage buffers at
 * bindings 0 to 7 and whose push constants are the first `push_bytes` of a 128-byte block.
 * A batch is a sequence of wq_dispatch calls made between wq_begin and wq_submit. A
 * submitted batch stays recorded in the slot it was begun in, and wq_replay runs it again
 * without recording it a second time: that is how a model generates a token a submit. Several
 * batches may be kept at once, a slot each, and one of them run while another is recorded.
 *
 * Every call clears the error of the call before it, so wq_error() describes the call that
 * just failed. Functions return 0 or NULL on failure.
 */
#ifndef WAEQ_VK_H
#define WAEQ_VK_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WQ_BINDINGS 8
#define WQ_PUSH_MAX 128

/* A function of the library's interface, which the library built from this file exports. A
 * Windows DLL exports nothing unless a function says so; the others export everything. */
#ifdef _WIN32
#define WQ_API __declspec(dllexport)
#else
#define WQ_API
#endif

typedef struct WqVk WqVk;

/* The names of the devices wq_create can open, one a line as "index<TAB>name<TAB>kind",
 * where kind is discrete, integrated, virtual or cpu. Writes at most `cap` bytes. */
WQ_API int wq_devices(char *out, size_t cap);

/* Open a device: `index` is a line of wq_devices, or -1 for the best one there is, which is
 * hardware when any is present. WQ_VK_DEVICE in the environment overrides `index`, and
 * WQ_VK_VALIDATE=1 asks for the validation layers where they are installed. */
WQ_API WqVk *wq_create(int index);
WQ_API void wq_destroy(WqVk *vk);
WQ_API const char *wq_error(void);

/* The device's name, its kind (0 cpu, 1 virtual, 2 integrated, 3 discrete), the shared
 * memory a workgroup may use and the largest range a storage buffer binding may cover. */
WQ_API int wq_info(WqVk *vk, char *name, size_t cap, int *kind, uint64_t *max_shared, uint64_t *max_range);

/* A buffer of `size` bytes. `device_local` 0 asks for memory the host can map, which on an
 * APU or a GPU with a large BAR is the device's own memory and needs no copy; 1 asks for the
 * device's own memory first and falls back to mapped memory where there is none. */
WQ_API uint32_t wq_buffer(WqVk *vk, uint64_t size, int device_local);

/* Free a buffer. A batch still recorded may bind it, so the buffer stays until no recorded
 * batch does: the other batches are left as they are, and run again. */
WQ_API void wq_free(WqVk *vk, uint32_t buffer);
WQ_API uint64_t wq_size(WqVk *vk, uint32_t buffer);

/* The mapping of a host-visible buffer, or NULL for one in device memory. */
WQ_API void *wq_map(WqVk *vk, uint32_t buffer);

/* Make bytes the host wrote through a mapping, and not through wq_write, the device's: nothing
 * where the mapping is coherent, as on an integrated GPU. `offset` and `size` bound what was
 * written. */
WQ_API int wq_flush(WqVk *vk, uint32_t buffer, uint64_t offset, uint64_t size);

/* Copy to and from a buffer. A buffer in device memory goes through a staging copy. A copy
 * lands before any batch recorded after it runs, so a batch being recorded may be written to. */
WQ_API int wq_write(WqVk *vk, uint32_t buffer, uint64_t offset, const void *data, uint64_t size);
WQ_API int wq_read(WqVk *vk, uint32_t buffer, uint64_t offset, void *data, uint64_t size);

/* A compute pipeline from SPIR-V. `push_bytes` is what its dispatches pass, 0 for none. */
WQ_API uint32_t wq_pipeline(WqVk *vk, const void *spirv, size_t bytes, uint32_t push_bytes);

/* Start a batch in slot `slot` (0 to 7). Any batch recorded in that slot before is dropped. */
WQ_API int wq_begin(WqVk *vk, int slot);

/* One dispatch in the batch: buffer `buffers[i]` at `offsets[i]` goes to binding i, and 0
 * leaves that binding unbound. The binding covers the buffer from its offset to its end. */
WQ_API int wq_dispatch(
    WqVk *vk,
    uint32_t pipeline,
    const uint32_t *buffers,
    const uint64_t *offsets,
    const void *push,
    uint32_t push_bytes,
    uint32_t x,
    uint32_t y,
    uint32_t z);

/* The same, for a dispatch that needs nothing the dispatches before it wrote: it is left to
 * run alongside them. A dispatch through wq_dispatch after it waits for all of them. */
WQ_API int wq_dispatch_independent(
    WqVk *vk,
    uint32_t pipeline,
    const uint32_t *buffers,
    const uint64_t *offsets,
    const void *push,
    uint32_t push_bytes,
    uint32_t x,
    uint32_t y,
    uint32_t z);

/* End the batch, run it and wait for it. It stays recorded. */
WQ_API int wq_submit(WqVk *vk);

/* Run the batch recorded in `slot` again, as it was recorded, and wait for it. */
WQ_API int wq_replay(WqVk *vk, int slot);

/* How many dispatches the batch recorded in `slot` holds: 0 when none is. */
WQ_API uint32_t wq_batch_length(WqVk *vk, int slot);

#ifdef __cplusplus
}
#endif
#endif
