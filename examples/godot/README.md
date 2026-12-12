# waeq in Godot

A `.waeq` archive generating text on the GPU from compute shaders alone. The page equations that
make the archive's weights and the language model that reads them are the SPIR-V of
[`shader/glsl`](../../shader/glsl), handed to Godot's `RenderingDevice` from GDScript. There is no
GDExtension and no Python at run time. It was run here on a Vulkan device, a Radeon under RADV;
Metal and other drivers are untested, and a weight is the Python decoders' to the bit only where
the device rounds as x86 does ([shader/README.md](../../shader/README.md)).

![The example window](../../docs/img/waeq-godot.png)

```gdscript
var device := RenderingServer.create_local_rendering_device()
var model := WaeqModel.open("res://model.waeq", device)        # or "equations", see below
var ids: PackedInt32Array = model.tokenizer.encode("The capital of France is")
model.set_sampling(0.7, 20, seed)                              # or leave it at 0 for the most likely token
model.begin(ids)                                               # the prompt, all but its last token
for i in 64:
    var token := model.step()                                  # one token: one list of dispatches
    print(model.tokenizer.decode(PackedInt32Array([token])))   # decode all of them at once for text in a script
model.close()
```

`WaeqModel.logits(ids)` gives a prompt's logits, a row a token, for scoring a line or guiding a
search.

## Running it

```sh
sh examples/godot/build.sh        # once, and whenever a shader changes: writes waeq/generated/
godot --path examples/godot -- --archive /path/to/model.waeq --go
```

`--go` generates on startup; without it, type a path and press Load. The archive is read straight
from disk, so it can sit anywhere, and nothing is imported into the project: a 1 GB model is a
1 GB file, not a resource.

Godot in headless mode has no rendering device, so this needs a window server. Two scripts run
without one and print a `RESULT` line of JSON:

```sh
# the tokenizer of an archive against transformers' ids (headless)
godot --headless --path examples/godot --script res://tests/tokenizer_check.gd -- --archive MODEL.waeq
# the model: generates, and prints the ids, to compare with waeq's own runtime
godot --path examples/godot --script res://tests/run_model.gd -- --archive MODEL.waeq --tokens 32
```

## What it does

The model is the Llama family's: an RMSNorm, rotary attention with grouped queries and a gated
MLP, which covers Llama, Mistral and Qwen2. Three lists of dispatches are made once at load: one
for a chunk of a prompt (16 rows), one that also scores it, and one for a token. A token is its
list over again, the last kernel advancing the position and putting the token it chose where the
first kernel reads.

Under `weights` (the default) every page equation is evaluated at load and a token reads float16.
Under `equations` each layer's tensors are evaluated into scratch by every token before it uses
them: a slower token, for a device that holds little more than the archive.

| Qwen2.5-1.5B, an AMD Radeon 8060S | `weights` | `equations` |
|---|---|---|
| float16 held apart from the archive | 3.09 GB | 0.47 GB (the embedding) |
| PCHIP 6-bit, 1.21 GB archive | 35 ms a token | 87 ms a token |
| entropy-coded levels, 4-bit, 0.78 GB archive | 36 ms a token | 1.2 s a token |

Both give the tokens `waeq.shader` gives in Python, token for token, greedy and sampled. The
entropy decoder is slow under `equations` for a reason of its own: a segment of its stream is
64 pages long and one thread's work, and the bit loop waits on itself.

## What reads what

- `waeq/waeq_model.gd`: the archive (header, manifest, arrays), the buffers, the three lists,
  the sampling. It is `src/waeq/shader/model.py` in GDScript, and where the two differ it is
  because Godot binds whole buffers: the key and value caches are one a layer, and plain float16
  tensors are copied out of the archive into buffers of their own.
- `waeq/waeq_tokenizer.gd`: the byte-level BPE of Qwen2, GPT-2 and Llama 3 from the
  `tokenizer.json` an archive bundles. Another kind of tokenizer leaves `model.tokenizer` null.
- `waeq/generated/`: the SPIR-V of every shader and the curve axis, written by `build.sh`
  (`waeq.shader.export`), and not kept in the repository.
- `main.tscn`: the window. Type, press Generate, and watch the tokens come.
