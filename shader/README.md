# The shaders

A `.waeq` archive run on a GPU, whole: the page equations that make its weights are compute
shaders, and so is the language model that reads them. The GLSL is in `glsl/`, one Vulkan compute
shader to a file. `src/waeq/shader` drives it from Python through a small Vulkan host in `host/`,
and `examples/godot` runs the same SPIR-V from GDScript on Godot's own rendering device, with
nothing of Python or of the host.

On Qwen2.5-1.5B-Instruct, on an AMD Radeon 8060S:

| | `weights` | `pages` | `equations` |
|---|---|---|---|
| what the device holds apart from the archive | 3.09 GB of float16 | 96 MB at 4 bits and 386 MB at 6: the levels of every page | 0.47 GB, the embedding |
| PCHIP 4-bit with 67-bit records, a 0.80 GB archive | 17.2 to 17.5 ms a token | 7.6 to 8.2 ms a token | 63 ms a token |
| PCHIP 6-bit, a 1.21 GB archive | 16 to 17 ms a token | 10.5 ms a token | 64 to 70 ms a token |
| entropy-coded levels, 4-bit, a 0.78 GB archive | 16 to 17 ms a token | as under `weights`: an entropy-coded page keeps no levels, so it is expanded | 1.1 s a token |
| a prompt of 400 tokens | 617 to 620 ms | 582 to 583 ms | |
| loading: payload uploaded, equations evaluated | 0.4 to 0.7 s | 0.3 s | 0.5 to 3.6 s |

`weights` evaluates every page equation once at load and a token reads float16: 57 to 62 tokens a
second, and a token sampled from the 40 most likely costs the same. A prompt goes in 16 rows at a
time, at 18 ms a chunk. `equations` keeps each layer's tensors off the device and evaluates them
into scratch by every token: a model that takes little more room than the file it came in, at 14
to 16 tokens a second. The spread in a token's time is the device's clock state between runs,
not a difference in the work.

`pages` expands no matrix. The levels of every page are made once at load, and the matrix kernels
read a tensor's coordinates where they lie in the archive and take each weight from its page's
level: 122 tokens a second at 4 bits and 95 at 6, where `weights` does 57, for 96 MB and 386 MB
held beside the archive where `weights` holds 3.09 GB. The logits of a prompt are `weights`' own
to the bit, and so are the tokens that follow it, greedy and sampled. What it reads for a weight
is the weight's coordinates and the page's share of its levels, 4.5 bits at 4 bits, 6 at 5, 8 at 6
and 11 at 7, against float16's 16; at 8 bits in pages of 512 the two come to the float16 they
would replace, so such a tensor is expanded as under `weights`; and so is everything no matrix
kernel reads, a norm's gain, a bias and the like, whatever an archive codes it in. A prompt is
hardly faster: a chunk of 16 rows takes 23 ms where `weights` takes 25, for a reason given under
[what is slow](#what-is-slow-and-what-is-not-here).

Against torch in float32 on the weights the device decoded, the logits of a prompt are within
1e-4 of values as large as 22 on the PCHIP archive and within 4e-5 on the entropy-coded one,
and 64 greedy tokens are the same on both. Forty tensors of each archive, sampled across the
layers, are the Python decoders' to the bit.

Two smaller models run the same way. Qwen3-0.6B normalises its queries and keys, which the 1.5B
does not: 1.5 GB held, 11 to 12 ms a token under `weights` and 26 to 28 under `equations`, logits
within 9e-5 of torch's. SmolLM2-360M-Instruct holds 0.72 GB and does 5 ms a token, within 3e-4.
Both give torch's 64 greedy tokens.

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
hold the model's `max_position_embeddings` and at most 4096 positions unless asked for more.
The residency is one of `weights`, `pages`, `equations` and `stream`, the last for a mixture of
experts too large for the device: all but the experts are held as under `pages`, and a step reads
each layer's experts its rows chose from the archive as it goes. `benchmarks/bench_shader` takes
`--residency weights,pages,equations`.

The layers are a family's: an RMSNorm, attention with grouped queries, and a gated MLP with
silu. What differs from one model to the next is read from the archive's config and from the
shapes and names of its tensors, so that each runs as it is:

- how each layer attends, in full or behind a sliding window, and which layers turn their
  queries and which leave them be;
- where it turns them to, from the tables of `waeq.shader.rope`: the position embedding as
  transformers makes it for the default scheme, for a linear scaling, for Llama 3's, for YaRN,
  and for LongRoPE with its long factors past the training length, over the first `rotary_dim`
  coordinates where only part of the head turns;
- a norm over each query and key before the turn, as Qwen3 has;
- matrices fused or apart, the queries, keys and values in one as Phi-3 keeps them, or a gate
  and an up in one; and biases where the family has them;
- a layer that routes each token among experts, beside an expert every token goes to where the
  model has one: Qwen3-MoE's, Qwen3.5's and Qwen2-MoE's softmax router, Flint's and GLM's sigmoid
  one, with GLM's correction to choose by and its groups to choose from. The router's weights are
  the config's, and the experts are read from the checkpoint, one tensor an expert;
- a learned logit a head in the softmax, attending to nothing, as Flint has;
- a linear attention in place of attending, as Qwen3.5 keeps in three layers of four. The layer's
  queries, keys and values go through a depthwise convolution of the last few tokens, and a gated
  delta rule writes each token into a state a head keeps, a matrix in float32 of 128 by 128 in
  the 9B, and reads the token's answer out of it. One kernel takes a prompt's chunk and a single token alike,
  a row at a time in the order they came;
- the gate on an attention layer's output, as Qwen3.5 has: each head's query matrix makes a gate
  after the head's queries, and the output goes under its sigmoid. And every norm of the family
  adds one to its gain before it multiplies by it;
- a residual kept in four streams, as GLM-5.3-Flash has: every block normalises the streams over
  the whole of them and puts them through a hyper-connection's function, and what comes out says
  what each stream gives the block, what the block gives each back, and how the streams are mixed,
  by a matrix that Sinkhorn's steps keep near doubly stochastic. The streams begin with the
  embedding's row and end in their mean;
- GLM-5.3-Flash's two attentions: Kimi's delta attention, a linear attention whose forget gate is
  a key channel's own, its queries, keys and values through a convolution each and its output
  under a gated norm; and a latent attention over the positions an indexer picks, its queries
  through a low rank, one latent a position for the keys and the values, nothing turned by a
  rotary embedding. Its gated activation is clamped where the config names a limit.

Held to torch in float32 on small models of Llama, Mistral, Qwen2, Qwen3, SmolLM3 and Phi-3, on
Qwen3-MoE, Qwen2-MoE and GLM's `Glm4Moe` with a dense layer first and in one group or two, on
Qwen3.5 with its layers in the family's order and the other way round, and as a checkpoint of it
is released, its text under a vision tower, and on Qwen3.5's mixture, on GLM-5.3-Flash with its
streams, both its attentions and its mixture, and on the three real
models above. Flint-1.1's layers are held to a reference written from its modelling
file, since transformers 5.15 has no Flint to run. The rotary tables of Gemma 3's and Olmo 3's,
which scale their full-attention layers alone, are transformers' to the bit, though a model of
theirs has not been run: the rest of their layers may be more than is here.

Anything else is refused from its config and its names alone, before a device is touched:
another activation, a router of a family these do not know, a rotation whose frequencies move with
the length of the sequence (`dynamic`, `proportional`), a layer of a kind these do not know, a
model whose every layer is a linear attention, or one whose linear attention's convolution keeps
a bias. A single tensor is
`waeq.shader.decode.decode(device, blob)`.

An archive encoded with `--curve-record` ([`docs/curve-records.md`](../docs/curve-records.md))
runs as it is: a `spline_quantile` page's curve is a 35-, 67- or 73-bit record in place of its
float16 knots, and `decode_spline_quantile` computes the knots from it first, to the bit the
Python decoders give, so nothing else in a step changes. Under `pages` the levels it makes from
the record are what the step reads. The levels alone are `levels_spline_record`'s, a thread to a
page: the other kernel gives a workgroup of 64 threads to a page for the 512 weights it
writes, and a page's five barriers cost more than the arithmetic of its levels, which was a
third of a GLM-5.3-Flash token under `stream` before it.

A linear-attention layer keeps two states a layer, and they are what a prompt starts from empty:
the convolution's last inputs, a channel's four, and the rule's, a head's matrix. `reset` empties
them and the cache needs no emptying, its positions saying what was never written. So a prompt is
prefilled in every token but its last, which the decode step takes: a chunk that would reach that
token is cut short of it, since the layer would otherwise read it twice.

A mixture is never held under `equations`: every expert of a layer would be evaluated at each
token, where the token goes to a few. Under `weights` a layer's experts go side by side in
float16 into two buffers, their gates and ups in one and their downs in the other, and must fit
one binding each, 4 GiB on the Radeon here. Under `pages` they stay where they lie: the levels
of a layer's experts go side by side into one buffer, with a table for each of their three
matrices that says of every expert where its coordinates and its levels begin. Either way a
token reads only the experts it chose, by a matrix kernel that takes the expert from a slot's
own choice.

Under `stream` a layer's experts are not held at all, and the rest is as under `pages`: a step is
recorded again as it runs, ends after each layer's router, and goes on once the experts its rows
chose are read from the archive into one buffer with room for a chunk's worth of picks, a slot a
matrix, their levels made in the batch that reads them. A model far larger than the device's
memory runs so, a token reading only the experts its rows chose.

`kept=N` keeps N experts of each layer on the device from step to step, the least recently
chosen the first out: a token that chooses one of them reads nothing for it, its pages and
their levels lying where the step that read them put them. The kept rooms are a block a layer,
bound on their own, since a binding and a table's word reach 4 GiB; the expert kernels run
once for the block of a layer's kept rooms and once for the rooms of a step's own, a table's
third word saying of every other expert that its pages are not there. A cut that chooses more
than half a layer's kept rooms at once, as a prompt's rows do between them, keeps what the
layer has and puts nothing out. On GLM-5.3-Flash the 32 most lately chosen experts of a layer
hold 54% of a token's picks over 200 tokens, and cost 18 GiB: 2.85 tokens a second, from 2.31.

A decoder step is recorded once as a batch of dispatches and run again for every token: it reads
its position from a small block of parameters that its last kernel advances, and writes the token
it chose where its first kernel reads, so between two tokens the host only submits. A dispatch
that needs nothing the one before it wrote goes alongside it, with no barrier between: the keys
and the values beside the queries. Its last kernel is the sampler, one workgroup: where a `top_k`
is set, the k-th largest logit is found in three passes over 2048 buckets, and a token is drawn
from those at or above it, by their shares under the temperature. Under `equations` a step is 536
dispatches for the 1.5B, under `weights` and `pages` 340.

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
position. `waeq.shader.rope` reads the parameters of each kind from the config as transformers
does, and its tables are transformers' own to the bit. A device's sine and cosine are
approximations whose error grows with the angle: on the Radeon under RADV a cosine is out by 3e-7
at 4 radians and by 3e-4 at 4096, which would turn a long prompt's queries by more the further in
they sit. llvmpipe is at 6e-8 throughout, and either way the table costs 2 MB.

A family that fuses its matrices keeps a row's keys and values after its queries, and its up
after its gate. The host binds a buffer at an offset into it and reads them where they lie, but
Godot binds whole buffers, so `slice` lifts each piece into a buffer of its own, and both runtimes
go through it to dispatch the same kernels in the same order.

The decoders are told the byte they write at, as they are told the bytes they read from: a
layer's experts are decoded into their two buffers where they will be read, with no copy made
after, which is the only way Godot could make them, binding whole buffers as it does.

A device binds so much of one buffer at a time, 4 GiB on the Radeon and 128 MiB on llvmpipe, and
an archive can be larger. A tensor whose pages lie past that reach is read from a binding that
begins up to 256 bytes before its first array, with its arrays found from there.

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
- **A kernel must not write over what it reads.** Qwen3's norms over its queries and keys were
  done in place, with one buffer bound as read-only and as writable in the same dispatch. Vulkan
  leaves that to the device: the Python host happened to come out right every time, and under
  Godot the logits of the same prompt differed from run to run, by a tenth. The normalised
  queries and keys go to buffers of their own.
- **...nor read through one binding what it writes through another.** The activation was left
  written over the gate it read, and the matrix kernel and the mixture's sum added a residual
  from a second binding of the buffer they wrote. The Python host came out right again. Under
  Godot, on the last row of a full chunk of 16 and on no other, the kernel after the activation
  multiplied the gate as it was before it, in 6 runs of 10; with a fresh submit just before the
  activation, in every run. All three kernels now read the value they overwrite through the one
  read-write binding they write by, so there is no second binding to give the same buffer.
- **A block of threads is wider than a narrow row.** The activation launches 64 threads a row,
  and a shared expert's row is 16 or 32 wide: the threads past the width indexed on into the next
  row and applied the activation to it a second time. The first row was always right and the
  second was right when its own block won the race: the Radeon did, llvmpipe did not. A thread
  past the width now returns.
- **A number decoded into half is not read as a float.** GLM's router chooses experts by a small
  correction the archive keeps, which was decoded into float16 like every weight and handed to a
  kernel that read floats: two halves for one number, near zero, so the experts were chosen by
  their raw scores. The one-group model passed by luck and the two-group one failed; the
  correction is read back and held in float32.
- **One submit that runs for seconds is taken for a hung GPU.** An entropy-coded archive's
  tensors, decoded one after another, took six to eight seconds in the one submit, and the driver
  reset the device. The decodes write buffers of their own and read the archive alone, so they are
  dispatched alongside each other (`Device.dispatch(..., independent=True)`), and the archive
  loads in 0.8 s under `weights`.
- **`exp` is left to the device.** It is within 4e-6 relative on both devices here, and the
  forward pass is held to torch to within float32 noise rather than to the bit.
- **A single token cannot show a wrong query.** A token attends to itself alone, and comes out
  with its own value whatever its query is. Qwen3.5's queries are cut a head at a time out of
  what its query matrix makes, and were first cut as one run of a row: a prompt of one token was
  torch's to 1e-7, and one of two was out by 0.2. A test of attention wants two tokens at the
  least.
- **A layer that keeps a state reads everything it is given.** The prefill took chunks of 16 up to
  the prompt's last token, and then the decode step took that token again. For two increments no
  family showed it: a position is the same however many times its key and value are written. With
  a linear-attention layer the token was read twice, and the logits that followed were out by a
  few hundredths. The last chunk is cut short of the last token, and `prompt_chunks` is held to
  that on its own.
- **A barrier need wait for what was written, not for what was read.** The host put a full
  barrier before each dispatch that needs one, which waits for the dispatch before to end its
  reads as well as its writes. Dispatches run in the order they were recorded, so a read has ended
  before a later dispatch writes over it: the barrier is from shader writes alone now, and a step
  is 3% the shorter for it.
- **A read past what a buffer holds returns nothing, at once, and says nothing.** A binding
  reaches 4 GiB, and a dispatch that reads further is done in no time. A harness that streamed
  one buffer larger than that measured 295 GB/s on a device whose memory does 235, and one that
  reads the same bytes over again measures its cache, 400 to 700 GB/s from 192 MB: it turns over
  enough copies to fill 3 GiB.
- **A binding of exactly 2^32 - 1 bytes reads nothing right on RADV.** It says a binding reaches
  that much of one buffer. A payload of 4.6 GiB bound whole, with every tensor lying within its
  first 4 GiB, decoded to nothing finite, where the same bytes in a buffer of their own decoded
  exactly; a range 256 bytes smaller reads right. So the host binds that much and says it through
  `wq_info`, and what lies past it is bound from nearer, as what lies past 4 GiB always was.
- **A push constant holds 32 bits of a byte.** A decoder told to write past 4 GiB into a buffer
  bound whole wraps to the buffer's start, and writes there: under `stream` with experts kept,
  the levels of layer 42 landed in layer 5's rooms. The Python host binds the buffer from 256
  bytes before the byte at most and tells the byte from there (`Equations.from_nearer`); a
  script that binds whole buffers only, as Godot's does, writes no further than 4 GiB into one.
- **A read that straddles a buffer's end is each device's own to answer.** A bias of an odd
  number of halves was read as a whole 32-bit word, half of it past the end of its buffer: the
  Radeon gave the half that was there, and llvmpipe the whole word as zero, so the last output
  lost its bias. A buffer of halves is padded to a whole word now, and both matrix kernels read
  words, the widest read that cannot straddle what a binding holds: the archive aligns a tensor to
  eight bytes and no wider.
- **A wave reads shared memory in lockstep, and hides a race.** The sampler's search for the k-th
  largest logit resets its shared buckets between passes, and thread 0's reset of one pass
  overtook threads still reading the last pass's result. On the Radeon a wave's 64 lanes step
  together and every read was done; llvmpipe runs threads in smaller groups, and a cut came out
  wrong. A barrier stands between the reads of one pass and the resets of the next.
- **The shaders reach the driver as glslc wrote them at `-O0`.** Its optimizer strips the names
  of the push block's members, which a dispatch is packed by, so it is left off, and the driver
  optimises when it builds the pipeline. It does not do everything, and a kernel has to ask for
  what it wants: the token's matrix kernel streams at memory speed because a lane asks for four
  steps of its words up front, into an array in registers, and uses them from there. A chunk's
  asks for four rows of x the same way, and for the same reason guards nothing it reads in its
  loop: asked at every read, whether the row was one the chunk held, each read became a branch,
  every load recorded before a branch is waited on, and the kernel read the matrix at 60 GB/s. A
  row past those the chunk holds reads the last one's x, and is never written; a column past
  those the row holds reads its last eight.
- **A buffer's fresh memory is neither zero nor always a number.** The two matrix kernels ask
  for four steps of a row's weights before they use the first, and a row of fewer steps is asked
  for the rest against zeros, from where its inputs would go on: the next row's, and past the
  last one. Zero times those is nothing while they are numbers, and the rows of a chunk past its
  tokens are never written. At home a driver's fresh memory came as zeros; GitHub's runner hands
  a buffer what an earlier free left, and there a prompt of one chunk came back as nothing but
  NaN. A column asked for past a row's end is the row's last eight now, for the weights as for
  the inputs. The parameters and tokens a model's first batches are recorded on are zeroed first,
  for the same reason: a token read from unzeroed memory takes the embedding past the end of its
  table. The tests open both models where every buffer starts as `0xFF`.

</details>

## What is slow, and what is not here

- **Under `pages` a token's matrices read 0.87 GB in about 7 ms at 4 bits**, their coordinates
  and the levels of their pages, where float16 is 3.09 GB in about 14.7; and a prompt's chunks
  are no faster to speak of. The token's kernel over pages takes its eight coordinates as
  sixty-four bits of the stream at any width, and makes a pair's word from two halves of a level
  word, in the page of the pair's first weight: a lane's step asks for three words where float16
  asks for four, and what it gains is the bytes it does not read. The kernel for a chunk
  multiplies every weight by sixteen rows of x and asks for those rows as it goes: it is bound by
  its reads of x and by nothing in the weights, so reading a quarter of the weight bytes takes a
  chunk from 25 ms to 23. A faster prompt is in that kernel's reads of x, and has not been tried.
  The levels are made once at load by the decoders in a mode that writes a page's `2^bits` levels
  and none of its weights.
- **A token reads the 3.09 GB of float16 in 16 to 17 ms, its matrices at 183 to 226 GB/s where
  the memory streams at 228 to 235.** A plain streaming read needs 160 workgroups in flight or
  more to do that: 40 do 125. The kernel gives a wave of 64 threads four outputs, a lane reading
  eight weights, four 32-bit words, a step with four steps of them asked for before the first is
  used, and nothing goes through shared memory, so a matrix of 8960 outputs is 140 waves. Of a
  15.4 ms step, the three large matrices of each layer take 11.1 ms at 208 to 210 GB/s and the
  head 2.1 ms at 226, the memory's own speed; the four attention matrices take 1.5 ms at 183,
  where there are 24 waves to a matrix and too few to fill the device. The rest is 0.7 ms: the
  340 dispatches' own cost, the norms 0.4 of it and the sampler 0.13. At the streaming speed the
  same bytes are 13.1 ms a token, 76 tokens a second: what is left to a token's kernels is 2 ms,
  most of it in those narrow matrices. The kernel was one workgroup of 256 threads to 64 outputs,
  staging the matrix through shared memory, and did 84 to 104 GB/s.
- **A prompt goes in 16 rows at a time, at 18 ms a chunk for the 1.5B**, whatever the chunk
  holds: four times faster than the kernel it had, and still short of the memory. It is the
  token's kernel with sixteen rows of x against each weight, a lane asking for four rows into
  registers as it uses the last four. It reads the large matrices at 160 to 170 GB/s where a
  token's kernel reads them at 210, and the narrow ones take 2.3 ms and the head 2.3 more. At
  the streaming speed a chunk's bytes are 13 ms. The kernel it had gave 64 outputs to a
  workgroup of 256 threads and staged a tile of the matrix through shared memory behind two
  barriers: too few waves for the narrow matrices, 23 to 48 GB/s on the large ones, and 81 ms.
- **What the host read back came slowly.** A buffer's memory was mapped uncached, and 64 MB
  came back in 313 ms, at 215 MB/s: a prompt's logits took three times as long to read as to
  compute. The staging buffer, and on an integrated GPU every buffer the host maps, now take
  the memory the host caches where the device has one, and 64 MB comes back in 2.5 ms. On a
  discrete GPU a mapped buffer keeps the device's own memory first, since a step under
  `equations` reads the whole archive from one.
- **The entropy decoder gives one thread to a segment of 64 pages.** A thread's bit loop waits on
  itself, a tensor of a few thousand pages is a few tens of threads, and a step under `equations`
  is 28 layers of that in sequence: 1.1 s a token. Alongside other tensors, as at load, it is
  fast enough. A stream that said where each page starts would let a thread take a page. Nor
  can a matrix kernel read an entropy-coded tensor as pages, a segment being read from its
  start a symbol at a time: under `pages` such a tensor is expanded as under `weights`, and on
  the 1.5B at 4 bits that is the 3.09 GB again.
- **llvmpipe holds a 128 MB buffer**, by its own limit: the tests run there, a real model does not.
- **Godot has no rendering device in headless mode**, with the Vulkan driver named or without:
  the example needs a window server, and a test of its model opens a window for each of its runs.
  Its tokenizer tests run headless.
- **Godot's runtime makes the default rotation's tables alone.** A model scaled another way, or
  with LongRoPE's, is refused there with a message saying so, and runs from Python.
- Sliding-window attention, Phi-3's part-turned head, every mixture of experts and Qwen3.5's
  layers are held to small models alone: no real model with any of them has been run, and the
  smallest named mixture is 61 GB in bf16. A Qwen3.5 of a real size has heads of 256 and states
  of 128 by 128, where the small ones have 32 and 16 by 16. There is one sequence at a time, no
  top-p, and no blend of a trajectory's pages: the virtual depth of the Python runtime is not in
  the shaders.
- **A linear-attention layer's kernel is not quick, and has not been made to be.** Each thread of
  a head makes the row's unit vectors over again, and the state is read from memory three times
  and written twice for each token. A real model has not been run to time it.

## Tests

```sh
PYTHONPATH=src python3 -m pytest tests/test_shader.py tests/test_shader_rope.py tests/test_shader_models.py tests/test_shader_glm5.py tests/test_shader_glm5_linear.py tests/test_shader_glm5_sparse.py tests/test_shader_glm5_model.py tests/test_shader_godot.py
```

They run on every device the host can open and skip themselves where there is none; the CI runs
them on lavapipe, Mesa's software Vulkan, and checks first that a device is there to run them on.
The decoders are held to the Python decoders' bits, both matrix kernels to NumPy, a chunk of
sixteen rows among them over the rows there are, the selecting one to an einsum over the expert
each slot chose, the router to NumPy in six of its shapes and on
ties, the mixture's sum in its three, the sampler on fixed logits to the shares it should draw,
and the model to torch in float32 on nine residency and codec combinations, with every prompt from
one token to a chunk and a ragged tail. A page's levels, read back, give its weights through the
blob's own coordinates to the bit; the kernels over pages give what the float16 kernels give on
the same weights, to the bit, at every width from 1 to 8 and over pages of 2 to 1,024 weights, a
slot's pages read through a table of experts and an embedding's rows read from its own; and a
model under `pages` gives the logits and the tokens it gives under `weights`, to the bit. An
archive that codes its tensors of one dimension in pages too, as `--quantize-1d` keeps them, is
opened under the three and is torch's, its gains and its biases expanded as under `weights`. A
mixture under `stream` is torch's too, the device holding none of its experts, and a cut reads
each layer's chosen and no other; with experts kept, one kept is read by nothing, a room put
out and filled again holds its new expert's bytes, and the slot a table leaves to another
dispatch writes nothing. GLM-5.3-Flash's hyper-connection gates, its clamped activation
and each of its two attentions are held to transformers' own modules, and the whole model to
transformers' `Glm5NextTextModel` on a tiny checkpoint written as the release names its tensors. A
buffer's bytes come back as they went in each kind of
buffer, past what the staging buffer holds at a time. Qwen3.5's kernels are each held to a
reference in double:
the convolution over a chunk and the state it leaves, the delta rule over a chunk and then a token
with the state it leaves, the gated norm, the gate, and a norm that adds one to its gain.

`test_shader_rope.py` holds the rotary tables of each kind to transformers' to the bit, Qwen3.5's
interleaved one among them, and `test_shader_models.py` a small model of each family to torch's
logits and greedy tokens, in both
residencies, and a layer's mixture with a dense one before it, with a shared expert under a gate
or without one, Qwen3.5 as a checkpoint under a vision tower, and Flint's layers to the reference
written from its modelling file.
`test_shader_godot.py` runs Godot itself: headless, the tokenizer against the tokenizers library
on files made there and on those in a Hugging Face cache, and its NFC against Unicode's; and
through the display, `examples/godot/tests/run_model.gd` on the tiny Llama in each of the three
codecs, against this runtime's logits and the tokens that follow a prompt, greedy and sampled.
Those skip where Godot is not installed, and the model's where it has no display. The families
above were run through the display too, on the same archives, and gave the same tokens.

## Layout

```
glsl/                 the shaders: decode_* (a page codec's pages to weights, where they are told to, or its
                      pages' levels alone), embed (the rows the tokens name; as embed_pages, from a page-coded
                      embedding), linear (a token, and 16 rows as linear16; over slots where each reads the expert
                      it chose; as linear_pages and linear16_pages, over a tensor's coordinates and its levels),
                      rmsnorm (with a gain a family adds one to, where it has one), rope, attention (with a sink a
                      head where the model has one), gate (the sigmoid of a head's gate over attention's output),
                      swiglu, route (a mixture's router), moe_sum (what its experts made, under their weights),
                      conv (a linear attention's convolution, over what its state holds), delta (its gated delta
                      rule, a row at a time, over the state a head keeps), gnorm (the rule's output under its
                      norm and gate), slice (a piece of each of a buffer's rows into a buffer of its own),
                      sample; waeq_float.glsl, what several share, and waeq_pages.glsl, what reads a matrix's pages
host/waeq_vk.c        the compute host: buffers, pipelines, recorded batches a slot each, and what binds them
build.sh              builds both into build/ (gitignored), as does the first use of either
src/waeq/shader/
  vk.py               the host through ctypes: Device, Buffer, Pipeline
  build.py, spirv.py  the shaders by name, and their push constants read from the SPIR-V
  decode.py           the page equations: PageData, Equations, a Code; the levels of a tensor's pages and
                      where the matrix kernels read them from (Pages)
  rope.py             the rotary tables, pure functions of a config, transformers' to the bit
  model.py            Shape (what an archive's model is, its layers, their experts and its linear attention), the
                      chunks a prompt is prefilled in, ShaderCausalLM
  export.py           what a Godot project takes: the SPIR-V, the curve axis, and the tables NFC takes
```
