# The shaders

A `.waeq` archive run on a GPU, whole: the page equations that make its weights are compute
shaders, and so is the language model that reads them. The GLSL is in `glsl/`, one Vulkan compute
shader to a file. `src/waeq/shader` drives it from Python through a small Vulkan host in `host/`,
and `examples/godot` runs the same SPIR-V from GDScript on Godot's own rendering device, with
nothing of Python or of the host.

On Qwen2.5-1.5B-Instruct, on an AMD Radeon 8060S:

| | `weights` | `equations` |
|---|---|---|
| float16 the device holds apart from the archive | 3.09 GB | 0.47 GB, the embedding |
| PCHIP 6-bit, a 1.21 GB archive | 35 to 52 ms a token | 107 to 128 ms a token |
| entropy-coded levels, 4-bit, a 0.78 GB archive | 43 to 44 ms a token | 1.2 s a token |
| loading: payload uploaded, equations evaluated | 0.5 to 0.9 s | 0.6 to 4 s |

`weights` evaluates every page equation once at load and a token reads float16. `equations` keeps
each layer's tensors off the device and evaluates them into scratch by every token: a model that
takes little more room than the file it came in. The spread in a token's time is the device's
clock state between runs, not a difference in the work.

Against torch in float32 on the weights the device decoded, the logits of a prompt are within
4e-4 of values as large as 29, and 24 greedy tokens are the same. Forty tensors of each archive,
sampled across the layers, are the Python decoders' to the bit.

## Running it

```sh
sh shader/build.sh        # glslc and a C compiler: the SPIR-V, and the host's library
PYTHONPATH=src python3 -m benchmarks.bench_shader MODEL.waeq --reference
```

```python
from waeq.shader.model import ShaderCausalLM

with ShaderCausalLM.from_waeq("model.waeq") as lm:      # the best device there is, or one by index or by name
    ids = lm.tokenizer()("The capital of France is")["input_ids"]
    lm.generate(ids, 64)                                     # the prompt and what followed it: greedy
    lm.generate(ids, 64, temperature=0.7, top_k=20, seed=7)  # sampled: a seed replays it exactly
    lm.logits(ids)                                           # [len(ids), vocab] of float32, to score a line
```

In a game, `examples/godot` is a Godot 4 project that does the same from GDScript on Godot's own
rendering device, and gives the same tokens.

`from_waeq(path, residency="weights", max_positions=None, verify_checksum=False)`: the caches
hold the model's `max_position_embeddings` and at most 4096 positions unless asked for more. The
model is the Llama family's, an RMSNorm, rotary attention with grouped queries and a gated MLP,
which covers Llama, Mistral and Qwen2; another activation, a scaled rotation or layers that attend
differently is refused from its config alone, before a device is touched. A single tensor is
`waeq.shader.decode.decode(device, blob)`.

A decoder step is recorded once as a batch of dispatches and run again for every token: it reads
its position from a small block of parameters that its last kernel advances, and writes the token
it chose where its first kernel reads, so between two tokens the host only submits. Under
`equations` a step is 536 dispatches for the 1.5B, under `weights` 340.

<details>
<summary><h2>The page equations, to the bit</h2></summary>

A weight is the Python decoder's to the bit only if every operation in it rounds as x86's does.
Sums and products do on any conforming device. Division and the conversion to float16 do not: the
Radeon under RADV divides to within an ULP and truncates to float16, and a PCHIP curve lands its
levels near the midpoints between two float16 values, so half of them came out one ULP off.
`glsl/waeq_float.glsl` makes both out of sums and products instead:

- `exact_div` is a quotient correct to the last bit without a division instruction that can be
  trusted: Dekker and Veltkamp's exact product for the reciprocal, a correction from the residual
  of a first estimate, and then a settling of the quotient against the exact residual, one
  rounding interval at a time, ties to even. It cannot lean on `fma` either, which RADV compiles
  unfused.
- `f32_to_f16_bits` and `f16_bits_to_f32` round to nearest, even on ties, in integer arithmetic:
  `packHalf2x16` truncates on RADV.

The tests hold both to NumPy's over every float32 that there is against a handful of divisors and
over every float16.

The RoPE factors are a table the host makes once, in float32 as torch makes them, a row a
position. A device's own sine and cosine are approximations whose error grows with the angle: on
the Radeon under RADV a cosine is out by 3e-7 at 4 radians and by 3e-4 at 4096, which would turn a
long prompt's queries by more the further in they sit. llvmpipe is at 6e-8 throughout, and either
way the table costs 2 MB.

</details>

<details>
<summary><h2>A device is not x86, and it is not another device</h2></summary>

Each of these was found by a test that passed on one device and failed on another, or by one that
passed until something larger ran.

- **Dispatches need a barrier between them.** Dispatches execute in the order they were recorded,
  but Vulkan leaves their memory to the caller: on RADV every dispatch of a chain read the values
  from before the batch. The host puts a full barrier before each dispatch that needs one.
  Godot's `RenderingDevice` does not either: ten dispatches in one list, each doubling what the
  one before wrote, end at twice the start.
- **A reduction's result is read before its slot is written over.** After a maximum is reduced
  into thread 0's slot of a shared array, every thread reads it there. The next stage wrote its
  own partial sums into the same slots with no barrier between: a slow thread took a sum for the
  maximum. The Radeon happened to pass; llvmpipe did not, and a 32-token prompt's logits were out
  by a tenth.
- **A freed buffer outlives the batch that binds it.** The Huffman tables of an entropy code were
  made for a dispatch and dropped when the call returned; the batch still bound them, and the
  next submit lost the device. Now a recorded dispatch pins the buffers it binds, and a buffer
  its caller freed goes when the last of them is recorded over.
- **One submit that runs for seconds is taken for a hung GPU.** An entropy-coded archive's
  tensors, decoded one after another, took six to eight seconds in the one submit, and the driver
  reset the device. The decodes write buffers of their own and read the archive alone, so they are
  dispatched alongside each other (`Device.dispatch(..., independent=True)`), and the archive
  loads in 0.8 s under `weights`.
- **`exp` is left to the device.** It is within 4e-6 relative on both devices here, and the
  forward pass is held to torch to within float32 noise rather than to the bit.

</details>

## What is slow, and what is not here

- **A token reads the 3.09 GB of float16 in 35 to 52 ms, at a third of what this device's memory
  can do.** A plain streaming read of the same memory does 228 GB/s where the step does 86 at its
  best. Of a 36 ms step, the three large matrices of each layer take 24 ms at 84 to 104 GB/s, the
  four attention matrices 6 to 7 ms at 16 to 66, and the head 2.8 ms at 164. The kernel gives 64
  outputs to a workgroup and walks the row of the matrix in tiles behind two barriers each, with
  the next tile not asked for until the last is used, and a 256-wide matrix is 4 workgroups. The
  rest is under 2 ms: the norms 0.6 of it and the sampler 0.4. At the streaming speed the same
  bytes are 13.5 ms a token, so about 65 tokens a second is what faster kernels could reach.
- **A prompt goes in 16 rows at a time**, about 100 to 160 ms a chunk for the 1.5B, whatever the
  chunk holds.
- **The entropy decoder gives one thread to a segment of 64 pages.** A thread's bit loop waits on
  itself, a tensor of a few thousand pages is a few tens of threads, and a step under `equations`
  is 28 layers of that in sequence: 1.2 s a token. Alongside other tensors, as at load, it is
  fast enough. A stream that said where each page starts would let a thread take a page.
- **llvmpipe holds a 128 MB buffer**, by its own limit: the tests run there, a real model does not.
- **Godot has no rendering device in headless mode.** The example needs a window server; its
  tokenizer check runs headless, and the rest was run through the display.
- Sliding-window attention is written and not run against a model that has one. There is one
  sequence at a time, no top-p, no mixture of experts, and no blend of a trajectory's pages: the
  virtual depth of the Python runtime is not in the shaders.

## Tests

```sh
PYTHONPATH=src python3 -m pytest tests/test_shader.py
```

They run on every device the host can open and skip themselves where there is none; the CI runs
them on lavapipe, Mesa's software Vulkan, and checks first that a device is there to run them on.
The decoders are held to the Python decoders' bits, both matrix kernels to NumPy, the sampler on
fixed logits to the shares it should draw, and the model to torch in float32 on six residency and
codec combinations, with every prompt from one token to a chunk and a ragged tail.

## Layout

```
glsl/                 the shaders: decode_* (a page codec's pages to weights), embed, linear (a token, and 16 rows
                      as linear16), rmsnorm, rope, attention, swiglu, sample; waeq_float.glsl, what several share
host/waeq_vk.c        the compute host: buffers, pipelines, recorded batches a slot each, and what binds them
build.sh              builds both into build/ (gitignored), as does the first use of either
src/waeq/shader/
  vk.py               the host through ctypes: Device, Buffer, Pipeline
  build.py, spirv.py  the shaders by name, and their push constants read from the SPIR-V
  decode.py           the page equations: PageData, Equations, a Code
  model.py            ShaderCausalLM
  export.py           what a Godot project takes: the SPIR-V, and the curve axis
```
