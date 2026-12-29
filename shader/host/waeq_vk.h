/* waeq_vk.h: the compute host of waeq's shaders.
 *
 * Enough Vulkan to make buffers, run SPIR-V compute shaders and read results back. The
 * shaders themselves, what the buffers hold and the order of the dispatches all live above
 * this file; nothing here knows of waeq.
 *
 * A pipeline is a SPIR-V compute module whose descriptors are eight storage buffers at
 * bindings 0 to 7 and whose push constants are the first `push_bytes` of a 128-byte block.
 * A batch is a sequence of wq_dispatch calls made between wq_begin and wq_submit, and it may
 * be ended more than once: wq_submit_later queues what was recorded since the last submit and
 * goes on, the next wq_dispatch recording another stretch of the same slot, so the device runs
 * one stretch while the host records the next. A submitted batch stays recorded in the slot it
 * was begun in, and wq_replay runs it again, its stretches in order, without recording it a
 * second time: that is how a model generates a token a submit. Several batches may be kept at
 * once, a slot each, and one of them run while another is recorded.
 *
 * What waits for what, while something is queued on the device and not yet run: wq_submit
 * waits for everything queued; wq_read and wq_write wait for everything queued, their bytes
 * racing what a queued stretch reads and writes otherwise; wq_begin waits for what its own
 * slot queued, which it resets and empties; wq_replay waits for its slot's, then queues its
 * stretches in order and waits. wq_flush waits not at all, and wq_free neither, a buffer a
 * queued stretch binds being held by the pins until the slot that queued it is begun again.
 *
 * The sets of the dispatches are kept in a table a slot holds, in pools a begin does not
 * reset: a set is kept for eight bindings the second time they are given, for under a stream
 * only about half of a token's bindings are the same from token to token. A buffer made or freed
 * empties every table, that a set made for one buffer's bytes is never bound again by its id;
 * the pools of an emptied table go at the slot's next begin.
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

typedef struct WqVk WqVk;

/* The names of the devices wq_create can open, one a line as "index<TAB>name<TAB>kind",
 * where kind is discrete, integrated, virtual or cpu. Writes at most `cap` bytes. */
int wq_devices(char *out, size_t cap);

/* Open a device: `index` is a line of wq_devices, or -1 for the best one there is, which is
 * hardware when any is present. WQ_VK_DEVICE in the environment overrides `index`, and
 * WQ_VK_VALIDATE=1 asks for the validation layers where they are installed. */
WqVk *wq_create(int index);
void wq_destroy(WqVk *vk);
const char *wq_error(void);

/* The device's name, its kind (0 cpu, 1 virtual, 2 integrated, 3 discrete), the shared
 * memory a workgroup may use and the largest range a storage buffer binding may cover. */
int wq_info(WqVk *vk, char *name, size_t cap, int *kind, uint64_t *max_shared, uint64_t *max_range);

/* A buffer of `size` bytes. `device_local` 0 asks for memory the host can map, which on an
 * APU or a GPU with a large BAR is the device's own memory and needs no copy; 1 asks for the
 * device's own memory first and falls back to mapped memory where there is none. */
uint32_t wq_buffer(WqVk *vk, uint64_t size, int device_local);

/* Free a buffer. A batch still recorded may bind it, a stretch queued on the device as much as
 * one recorded only, so the buffer stays until no recorded batch does: the other batches are
 * left as they are, and run again. Nothing waits here. */
void wq_free(WqVk *vk, uint32_t buffer);
uint64_t wq_size(WqVk *vk, uint32_t buffer);

/* The mapping of a host-visible buffer, or NULL for one in device memory. */
void *wq_map(WqVk *vk, uint32_t buffer);

/* Make bytes the host wrote through a mapping, and not through wq_write, the device's: nothing
 * where the mapping is coherent, as on an integrated GPU. `offset` and `size` bound what was
 * written. */
int wq_flush(WqVk *vk, uint32_t buffer, uint64_t offset, uint64_t size);

/* Copy to and from a buffer. A buffer in device memory goes through a staging copy. Everything
 * queued on the device ends first, so the copy lands before any batch recorded after it runs,
 * and what the device wrote of a queued stretch is the host's to read. */
int wq_write(WqVk *vk, uint32_t buffer, uint64_t offset, const void *data, uint64_t size);
int wq_read(WqVk *vk, uint32_t buffer, uint64_t offset, void *data, uint64_t size);

/* A compute pipeline from SPIR-V. `push_bytes` is what its dispatches pass, 0 for none. */
uint32_t wq_pipeline(WqVk *vk, const void *spirv, size_t bytes, uint32_t push_bytes);

/* Start a batch in slot `slot` (0 to 7). Any batch recorded in that slot before is dropped:
 * what that slot has queued on the device ends first, then its command buffers are reset, its
 * pools emptied and its pins let go. What another slot has queued is left as it is. A batch
 * being recorded in another slot refuses it; the slot that is recording may be begun again,
 * which drops what was recorded of it and not submitted. */
int wq_begin(WqVk *vk, int slot);

/* One dispatch in the batch: buffer `buffers[i]` at `offsets[i]` goes to binding i, and 0
 * leaves that binding unbound. The binding covers the buffer from its offset to its end. */
int wq_dispatch(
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
int wq_dispatch_independent(
    WqVk *vk,
    uint32_t pipeline,
    const uint32_t *buffers,
    const uint64_t *offsets,
    const void *push,
    uint32_t push_bytes,
    uint32_t x,
    uint32_t y,
    uint32_t z);

/* End the batch, run it and wait for it. It stays recorded. What a wq_submit_later queued
 * before has ended too by the time it gives back. */
int wq_submit(WqVk *vk);

/* End the stretch recorded since the last submit, queue it, and go on: the device runs it while
 * the host records what follows, which goes to another command buffer of the same slot. The
 * stretches of a slot run in the order they were queued, and one reads what the one before it
 * wrote. Needs timeline semaphores, and is refused where the device has none. Nothing waits
 * here: the next wq_submit, wq_read or wq_write waits for everything queued. */
int wq_submit_later(WqVk *vk);

/* Run the batch recorded in `slot` again, its stretches in order, and wait for the last of
 * them. */
int wq_replay(WqVk *vk, int slot);

/* How many dispatches the batch recorded in `slot` holds: 0 when none is. */
uint32_t wq_batch_length(WqVk *vk, int slot);

/* SCRATCH INSTRUMENT, to be taken out before any commit. */
int wq_progress(WqVk *vk, uint64_t *queued, uint64_t *done);
int wq_await_progress(WqVk *vk, uint64_t last, uint64_t *done, uint64_t *when_ns);

#ifdef __cplusplus
}
#endif
#endif
