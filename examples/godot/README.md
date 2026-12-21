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
var model := WaeqModel.open("res://model.waeq", device)        # or "equations" or "pages", see below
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

Godot in headless mode has no rendering device, so the model needs a window server. Two scripts
print a `RESULT` line of JSON:

```sh
# the model, through the display: what it generates, or a prompt's logits with --logits
godot --path examples/godot --script res://tests/run_model.gd -- --archive MODEL.waeq --tokens 32
# the tokenizer, headless: against ids known to be right
godot --headless --path examples/godot --script res://tests/tokenizer_check.gd -- --archive MODEL.waeq
```

The tokenizer check holds an archive's tokenizer to the cases in `tests/tokenizer_cases.json`,
which are Qwen2.5's; `--cases FILE` gives it others, with ids from transformers. `run_model.gd`
takes a prompt as ids, `--ids 1,5,7`, where the archive's tokenizer is not one this reads, and
prints the logits of every token of it with `--logits`. The tests run both scripts themselves
(`PYTHONPATH=src python3 -m pytest tests/test_shader_godot.py`): the tokenizer headless, on cases
they make for the models in a Hugging Face cache, and the model through the display, on a small
archive in each of the three codecs and a tiny mixture of experts, under `weights`, `equations`
and `pages`, and an archive whose curves are records and one whose tensors of one dimension are
coded in pages too, against what `waeq.shader` gives in Python: its logits, and the tokens that follow a
prompt of two chunks, greedy and sampled. They skip where Godot is not installed, and the model's
where it has no display.

## What it does

The model is of the families `waeq.shader` runs from Python, Llama, Mistral, Qwen2 and Qwen3,
SmolLM 2 and 3 and Phi-3, each as its config says it attends and turns
([shader/README.md](../../shader/README.md)), and Qwen3-MoE, Qwen2-MoE, GLM's `Glm4Moe` and
Flint-1.1, whose layers route each token among experts beside an expert every token goes to, with
the learned logit a head that Flint has in its softmax. Under `weights` and `equations` a mixture
is held side by side in float16, and under `equations` it is refused at `open`, with the reason in
the log; under `pages` its experts stay where they lie in the archive, the levels of all their
pages in one buffer a layer, and a slot reads the pages of the expert its token chose through a
table that says where they begin.

Qwen3.5 runs too, with its mixture: three layers of four keep a linear attention, which holds what
it has read in a state of its own, a buffer a layer for its convolution and one for its delta
rule, emptied when a prompt begins; the fourth gates its attention output and turns a quarter of
each head. A checkpoint of the family as released keeps its text under a vision tower, under
`text_config` and `model.language_model`: the text is read through both, and the tower is left
where it lies.

One dense family is left out here: this script makes the tables of the default rotary position
alone, and a model scaled another way, or with LongRoPE's, is refused at `open` with a message
saying so. Any archive that is not run has its reason in the log, and `open` returns null.

Three lists of dispatches are made once at load: one for a chunk of a prompt (16 rows), one that
also scores it, and one for a token. A token is its list over again, the last kernel advancing the
position and putting the token it chose where the first kernel reads. A barrier stands before a
dispatch that reads what the one before it wrote; the keys and the values, which need nothing of
the queries, are dispatched alongside them with no barrier between, and the next dispatch that
needs one of them waits for all three.

Under `weights` (the default) every page equation is evaluated at load and a token reads float16.
Under `equations` each layer's tensors are evaluated into scratch by every token before it uses
them: a slower token, for a device that holds little more than the archive. Under `pages` nothing
is expanded to float16 that a kernel can read without it: the levels of a page-coded tensor's
pages are made once at load, and a step's matrix kernels read the tensor's coordinates straight
from the archive and take each weight from its page's level, so the device holds the archive and
the levels and a token reads fewer bytes than float16 would. Only a matrix is read from its pages.
Expanded as under `weights` all the same: the entropy code, which has no levels to keep, and
everything no matrix kernel reads, a norm's gain, a bias, a router's correction and a
linear-attention layer's convolution, whatever an archive codes them in.

| Qwen2.5-1.5B, an AMD Radeon 8060S | `weights` | `equations` |
|---|---|---|
| float16 held apart from the archive | 3.09 GB | 0.47 GB (the embedding) |
| PCHIP 6-bit, 1.21 GB archive | 17 ms a token | 65 to 70 ms a token |
| entropy-coded levels, 4-bit, 0.78 GB archive | 17 ms a token | 1.1 s a token |

Both give the tokens `waeq.shader` gives in Python, token for token, greedy and sampled. On
Qwen2.5-1.5B-Instruct, Qwen3-0.6B and SmolLM2-360M-Instruct a prompt's logits are Python's to
within 2e-5, 2e-5 and 3e-3 of values as large as 23, under either residency, on prompts of a few
tokens and of two chunks; on a small model of each dense family, to within 2e-7, of each mixture
of experts, to within 4e-6, and of Qwen3.5, its mixture and its checkpoint under a vision tower,
to within 2e-7. The entropy decoder is slow under `equations` for a reason of its own: a segment
of its stream is 64 pages long and one thread's work, and the bit loop waits on itself.

## What reads what

- `waeq/waeq_model.gd`: the archive (header, manifest, arrays), the buffers, the three lists,
  the sampling. It is `src/waeq/shader/model.py` in GDScript, and where the two differ it is
  because Godot binds whole buffers: the key and value caches are one a layer, a linear-attention
  layer's two states are one a layer each, plain float16
  tensors are copied out of the archive into buffers of their own, and, under `weights` and
  `equations`, a layer's experts are decoded side by side into two buffers of their own, the
  decoders being told the byte to write at. Under `pages` the payload is bound whole and a kernel
  reads a tensor's coordinates by the byte they begin at; a layer's experts keep one buffer of
  levels between them and three small tables that say of each expert where its pages begin. A
  router's correction comes back off the device into float32, which is how the router
  reads it. A matrix a family fuses is cut into its pieces by the `slice` shader, here as in
  Python.
- `waeq/waeq_tokenizer.gd`: the byte-level BPE of Qwen, SmolLM, GPT-2 and Llama 3 from the
  `tokenizer.json` an archive bundles, read as the tokenizers library reads it: merges written
  either way, each kind of split, an NFC normaliser, the special tokens a template lays round a
  prompt, and bytes a vocabulary never learnt. Another kind of tokenizer, or anything in a file
  this does not know, leaves `model.tokenizer` null and says what in the log. A null character
  cannot be in a Godot `String`, so none reaches it: the engine turns one into U+FFFD.
- `waeq/generated/`: the SPIR-V of every shader, the curve axis and the tables NFC takes, written
  by `build.sh` (`waeq.shader.export`), and not kept in the repository.
- `main.tscn`: the window. Type, press Generate, and watch the tokens come.
