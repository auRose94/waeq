# Page curve records

**Status:** 2026-12-21. Built and measured. The record is in the codecs, the command line, the bit
plans, the runtime's gating, the compute shaders and the Godot example, and in WoEQ's decoder, on
the CPU and in its HIP kernels (WoEQ's `record-hip`). Three widths are offered on the command line:
67, 73, and 35 since it passed the test set for it. The loader asks the installed WoEQ module
whether it reads the record (`reads_curve_records`) and, from one that is from before it, decodes
a record archive here. Every archive that does not ask for a record is byte for byte what it was.

## The idea in one paragraph

A page of `spline_quantile` stores its curve as eight float16 knots: 128 bits for 512 weights, 0.25
of the 4.25 bits a parameter of a 4-bit archive. The knots do not need the room. The float32 fit
scores the same as its float16 storing to 0.0001 dB at every width from 3 to 8 bits. And what a
curve costs by is the spacing between its levels: the same knot error (RMS 0.0045 of the page's
RMS) costs 0.04 dB with the weights assigned to the stored curve, and 1.34 dB with the indices of
the float16 curve kept, because a level that moves takes its cell's boundary with it. So a page's
record keeps what a curve needs and drops the rest. Its largest knot in float16 is the page's
scale and one of its two tails. The other tail is a share of it. The six inner knots are one of 64
curves fitted to the tensor, each with a small difference of its own. That is 67 or 73 bits a page;
with a thousand curves and no difference, 35.

## What the probe measured, before anything was built

A probe outside the repo, on 2026-12-19: five tensors of each of Qwen2.5-1.5B-Instruct,
Qwen3-0.6B and SmolLM2-360M (L14 `down_proj`, L26 `gate_proj`, L14 `q_proj`, L7 `o_proj` and 4,096
rows of the embedding), with the encoder's own fit. The curves and the steps were fitted on the
even pages and every page was scored on the odd ones, its weights assigned to the stored curve,
against the float16 curve of the same pages. The probe's arithmetic was float (float16 steps, a
tail in 255ths), where the format below rounds the steps to powers of two and the tail to 256ths;
[what it costs and what it saves](#what-it-costs-and-what-it-saves) measures the format as built.

Tensor SNR in dB against the float16 curve, the mean over the five tensors, at 4, 6 and 8 bits:

| Record | Bits a page | Qwen2.5-1.5B | Qwen3-0.6B | SmolLM2-360M |
|---|---:|---|---|---|
| 64 curves, 7 bits an inner knot | 73 | -0.004 / -0.005 / -0.007 | -0.001 / -0.002 / -0.005 | -0.004 / -0.003 / -0.009 |
| 64 curves, 6 bits | 67 | -0.004 / -0.006 / -0.013 | -0.001 / -0.003 / -0.012 | -0.005 / -0.005 / -0.015 |
| 1024 curves, no difference | 35 | -0.110 / -0.103 / -0.068 | -0.083 / -0.092 / -0.058 | -0.124 / -0.113 / -0.075 |
| int8 fixed-point knots, for scale | 80 | -0.002 / -0.007 / -0.035 | -0.001 / -0.008 / -0.032 | -0.002 / -0.008 / -0.038 |
| posit8 knots, for scale | 64 | -0.175 / -0.352 / -1.739 | -0.185 / -0.354 / -1.656 | -0.076 / -0.313 / -1.803 |

From 0.3 to 0.6% of pages have an inner knot farther from its curve than its code holds. The code
is clipped there and the cost is in the numbers.

What a record saves on the 1.5B's 4-bit archive (3,014,784 pages, 797.0 MiB with float16 knots):

| Record | Bits a page | bits/param | Saved |
|---|---:|---:|---:|
| float16 knots | 128 | 4.250 | |
| 73 | 73 | 4.143 | 19.8 MiB |
| 67 | 67 | 4.131 | 21.9 MiB |
| 35 | 35 | 4.068 | 33.4 MiB |

The README's yardstick for a change of this kind is +0.45 dB of tensor SNR (the v3 page codec),
which measured +0.002 +/- 0.009 nats on the whole model.

Three things shaped the format:

- **The tails want absolute precision.** They serve a page's outliers. A first probe coded them
  logarithmically, in units of the page's RMS, and lost 1.3 dB at 8 bits; anchored on the page's
  largest knot they cost less than at any other width.
- **More curves buy little.** From 16 to 1024 of them, with no difference coded, moved the loss
  at 4 bits from 0.25 to 0.11 dB. The bits belong in the difference each inner knot keeps.
- **It must be encoded against.** Rewriting the knots of an existing archive and keeping its
  indices is not a record: with the same knot error it loses 1.34 dB at 8 bits.

## The format

A page-coded tensor, or a basis tensor of a `hybrid` trajectory, stored as a `spline_quantile`
blob. The arrays of today are `x_knots`, `y_knots` and `packed_idx`; with a record `y_knots` is
replaced by three arrays:

| Array | dtype | Holds |
|---|---|---|
| `x_knots` | float32, 8 | the knot positions, every page's, as today |
| `knot_records` | uint8 | one record a page, bit-packed, the first page's at the first bit |
| `curve_templates` | int16, (curves, 6) | each curve's six inner knots, in steps of 2^-s_k of the page's maximum |
| `curve_steps` | uint8, 6 | s_k, the step exponent of each inner knot |

Meta: `curve_record`, the record's width in bits; and `bits`, `num_knots`, `page_size`, `num_pages`
and `pad` as today. A record is `16 + 1 + 8 + log2(curves) + 6 * inner_bits` bits wide, so its
width and the shape of `curve_templates` say everything about its layout.

A record's fields, least significant bit first, in the bitstream `pack_bits` writes:

| Field | Bits | Holds |
|---|---:|---|
| `maximum` | 16 | the float16 bits of M, the larger in magnitude of the page's two tail knots (the first and the last); 0 for a page whose M is 0, whose record is zeros |
| `end` | 1 | 1 when the last knot is that end, 0 when the first is; two tails equal in magnitude give 1 |
| `tail` | 8 | t, the other tail's magnitude as a share of M |
| `curve` | log2(curves) | the index of the page's curve |
| `residual` | inner_bits, two's complement | an inner knot's difference from its curve, in steps; six of them, from the second knot to the seventh |

A decoder computes the page's knots as float16 numbers, and nothing after that changes:

```
M       = float16(maximum), never negative
held    = +M when end, else -M              # the last knot when end, the first when not
other   = -t * 2^-8 * M when end, +t * 2^-8 * M when not; +0 when t is 0
inner_k = M * (templates[curve][k] + residual_k) * 2^-s_k      for the six inner knots
```

then puts the knots in order (the first knot is `other` when `end` and `held` when not, the last
the other of the two), takes a running maximum over them, and rounds each once, to float16, ties
to even. A knot the maximum clamped is the knot that clamped it. M has eleven significant bits,
t eight, and the integer of an inner knot at most thirteen (a curve is kept within 4095 and a
difference within 64), so each product is exact in float32 and every decoder gets the same knots.
Before the running maximum they need not be monotone: a residual that was clipped puts a knot
past its neighbour, and so does a knot that rounds up across a step while the next rounds down,
when two fitted knots sit within a step of each other. The running maximum is what makes every
page monotone, and no decoder may skip it.

Three things a decoder in another language needs to know:

- A knot that is zero is +0, the pattern 0x0000, whichever way it got there: it was zero, or too
  small for float16, and whatever the maximum made of the two zeros. A decoder sees to that
  after the running maximum, so no comparison of a -0 with a +0 is left to it. A page whose M is
  0 has eight knots of 0x0000.
- A rounding to even is monotone, so a decoder may round each product before the running maximum
  instead; the bits are the same.
- The last byte's spare bits are zero from the encoder, and no decoder reads them.

A decoder checks nothing. The encoder never writes a negative `maximum`, a step above 12, a curve
beyond 4095 or a residual outside its code; a record it did not write decodes to whatever the
formulas give. The one place decoders may then differ is a `maximum` that is an infinity or not a
number at all: each language's running maximum treats it its own way, and nothing guards it,
because no encoder writes one.

A record is used for a blob only when the fit gives eight knots and at least eight levels (3 to 8
bits), the blob has at least as many pages as there are curves, the record with its tables takes
fewer bytes than the float16 knots it replaces (the stream, the templates and the steps, each
array padded to eight bytes as the container stores it, against 16 bytes a page: from 103 pages
at 67 bits, 115 at 73 and 1,059 at 35), and every knot is finite with every page's first at most
0 and its last at least 0. Anywhere else the blob keeps `y_knots` and has no `curve_record`.

## Encoding a tensor

1. The fit of today gives the float16 knots of every page, (pages, 8).
2. The sample: every page when there are at most 16,384, else the 16,384 pages at indices
   floor(i * pages / 16384). Pages whose M is 0 are left out of it. For each, n_k = knot_k / M
   for the six inner knots, in float64.
3. The curves: Lloyd's algorithm over the sample, as many curves as the record has.
   - The first curve is the point nearest the sample's mean; each next one is the point farthest
     from the curves so far, squared distance over the six knots, ties to the lowest index.
   - Then up to 25 times: a point takes its nearest curve (ties to the lowest index); a curve
     moves to the mean of its points, and an empty one takes the point farthest from its curve.
     It stops when no point changes curve.
   - A squared distance is the six terms added from the first knot to the last. A mean is the
     exactly rounded sum of its points' coordinate divided by their count (`math.fsum`), so the
     result does not depend on a language, a thread count or an order of summation.
4. The steps: for each inner knot k, r_k is the 99.9th percentile of |n_k - curve_k| over the
   sample (`numpy.quantile`, linear), and with inner_bits > 0
   s_k = floor(log2((2^(inner_bits-1) - 1) / r_k)), kept to 0..12 and 12 when r_k is 0 (the
   exponent read as `math.frexp` gives it, so no logarithm's last bit moves it); with
   inner_bits = 0, s_k is 12. A curve is rounded to its knots' steps:
   templates[c][k] = round_half_even(curve_k * 2^s_k), kept within + or - 4095.
5. The records, for every page of the tensor: its curve is the nearest by the same distance to the
   curves as rounded; `residual_k` is
   round_half_even((knot_k / M - templates[c][k] * 2^-s_k) * 2^s_k), clipped to the code's range;
   `maximum`, `end` and `tail` are as the table says, with t = round_half_even(256 * |tail| / M),
   at most 255. A page whose M is 0 has a record of zeros.
6. The encoder unpacks what it packed, and the weights take their coordinates against the levels
   of those knots: the float32 evaluation of the float16 knots, as the decoder gives them.

The fit reads a tensor's pages in page order and its arithmetic is fixed, so pages fitted in
chunks on a worker pool give the bytes the whole-tensor path does.

## The records

| Record | Curves | Bits an inner knot | Bits a page | bits/param at 4-bit coordinates | Saved on the 1.5B's 4-bit archive |
|---|---:|---:|---:|---:|---:|
| 73 | 64 | 7 | 73 | 4.143 | 19.6 MiB |
| 67 | 64 | 6 | 67 | 4.131 | 21.7 MiB |
| 35 | 1024 | 0 | 35 | 4.068 | 31.3 MiB |

All three are offered. 35 was built with the others and held back until it passed the test set
for it, at the end of [what it costs and what it saves](#what-it-costs-and-what-it-saves).

## Where it plugs in

- `CodecConfig.curve_record`: 0 for float16 knots (the default), or a record's width. It is in the
  archive's manifest only when it is not 0, so an archive that does not use it keeps the manifest
  it had.
- `waeq encode --curve-record {67,73,35}`, and `waeq plan-bits`, whose budget counts the curve at
  record_bits / 512 instead of `CURVE_BITS`.
- The page codecs: `spline_quantile` on its own and as the page codec of `hybrid`, where every
  basis tensor has the curves of its own pages; and `dct_block` where its curve is the PCHIP one.
  A Chebyshev curve has no knots to record and the option does nothing there.
- Error compensation: `PageQuantizer` fits the record and takes its levels from the decoded knots,
  so the coordinates GPTQ chooses are against the curve the archive will have.
- The decoders. This package unpacks the knots and goes on as today. The compute shaders compute
  a page's knots from its record in `decode_spline_quantile.comp`, where they read the float16
  knots today, and the Godot example runs the same shader. Under the residency `pages` the levels
  are all a page is turned into: the decoders make them once at load, from the record, and the
  matrix kernels read the coordinates in place, so a token never waits on a knot
  ([shader/README.md](../shader/README.md)). WoEQ's Rust decoder reads the record too: a page's
  knots come from its record in the kernel on the GPU, so a record archive runs there as it lies,
  and on the CPU a blob's records are expanded once into the knots they stand for, after which the
  decode goes on as with stored ones. The loader asks the installed module whether it does, with
  `reads_curve_records`; a module from before the record has no such word, and from one of those
  the loader keeps a record archive and decodes it here.

## What it costs and what it saves

`benchmarks/bench_curve_record.py` measures the record as built, through the real codec, and
writes `results/curve_record_tensors.json` and `results/curve_record_qwen25-1.5b.json`:

```
python -m benchmarks.bench_curve_record tensors
python -m benchmarks.bench_curve_record model SRC_DIR OUT_DIR
```

**Per tensor.** Five tensors of each of three models, at 3 to 8 bits, every page of each, the
weights assigned to the curve the archive will hold. What a record's curve costs against the
float16 one, in dB of tensor SNR, the mean over a model's five tensors:

| Record | Qwen2.5-1.5B | Qwen3-0.6B | SmolLM2-360M |
|---|---|---|---|
| at 3, 4, 5, 6, 7, 8 bits | | | |
| 67 | 0.001 / 0.001 / 0.001 / 0.002 / 0.005 / 0.011 | 0.000 / 0.000 / 0.001 / 0.001 / 0.004 / 0.009 | 0.001 / 0.001 / 0.001 / 0.002 / 0.006 / 0.011 |
| 73 | 0.000 / 0.000 / 0.000 / 0.001 / 0.002 / 0.006 | 0.000 / 0.000 / 0.000 / 0.001 / 0.002 / 0.005 | 0.000 / 0.000 / 0.000 / 0.001 / 0.002 / 0.006 |
| 35 | 0.033 / 0.067 / 0.091 / 0.076 / 0.072 / 0.060 | 0.025 / 0.052 / 0.074 / 0.064 / 0.065 / 0.056 | 0.023 / 0.045 / 0.059 / 0.050 / 0.053 / 0.047 |

The worst of the fifteen tensors costs 0.024 dB at 67, 0.014 at 73 and 0.115 at 35. No tensor fell
back to float16 knots. At most 0.22% of pages have a residual that its code clipped, and none at
35, which codes no residual. The README's yardstick for a change of this kind is +0.45 dB.

**On the whole model.** Qwen2.5-1.5B-Instruct at 3, 4, 5 and 6 bits with nearest rounding and at 4
and 5 with GPTQ, on the eight passages and 1,006 tokens of the README's evaluation. Each record is
paired, token by token, against the archive of the same width and method with float16 knots.
Encodes are at 8 threads, the float16-knot baselines timed apart from the grid with their
calibration statistics warm; two rows measured at 4 threads say so rather than a ratio.

| Width | Record | Archive | bits/param | Saved against float16 knots | Paired NLL against float16 knots | Encode |
|---|---:|---:|---:|---:|---|---:|
| 3 bits | float16 knots | 613.0 MiB | 3.251 | | | 65 s |
| 3 bits | 73 | 593.5 MiB | 3.145 | 19.6 MiB (3.2%) | +0.000 +/- 0.007 nats | 127 s (2.0x) |
| 3 bits | 67 | 591.3 MiB | 3.133 | 21.7 MiB (3.5%) | -0.017 +/- 0.009 nats | 129 s (2.0x) |
| 3 bits | 35 | 581.8 MiB | 3.081 | 31.3 MiB (5.1%) | -0.033 +/- 0.024 nats | 741 s (11.4x) |
| 4 bits | float16 knots | 797.0 MiB | 4.251 | | | 67 s |
| 4 bits | 73 | 777.5 MiB | 4.145 | 19.6 MiB (2.5%) | +0.000 +/- 0.005 nats | 125 s (1.9x) |
| 4 bits | 67 | 775.3 MiB | 4.133 | 21.7 MiB (2.7%) | +0.010 +/- 0.007 nats | 181 s at 4 threads |
| 4 bits | 35 | 765.8 MiB | 4.081 | 31.3 MiB (3.9%) | +0.010 +/- 0.020 nats | 729 s (10.9x) |
| 5 bits | float16 knots | 981.0 MiB | 5.251 | | | 89 s |
| 5 bits | 73 | 961.5 MiB | 5.144 | 19.6 MiB (2.0%) | +0.001 +/- 0.002 nats | 150 s (1.7x) |
| 5 bits | 67 | 959.3 MiB | 5.133 | 21.7 MiB (2.2%) | +0.003 +/- 0.003 nats | 149 s (1.7x) |
| 5 bits | 35 | 949.8 MiB | 5.081 | 31.3 MiB (3.2%) | +0.008 +/- 0.012 nats | 756 s (8.5x) |
| 6 bits | float16 knots | 1165.1 MiB | 6.251 | | | 103 s |
| 6 bits | 73 | 1145.5 MiB | 6.144 | 19.6 MiB (1.7%) | +0.001 +/- 0.002 nats | 168 s (1.6x) |
| 6 bits | 67 | 1143.3 MiB | 6.133 | 21.7 MiB (1.9%) | +0.002 +/- 0.003 nats | 171 s (1.7x) |
| 6 bits | 35 | 1133.8 MiB | 6.081 | 31.3 MiB (2.7%) | +0.010 +/- 0.007 nats | 719 s (7.0x) |
| 4 bits with GPTQ | float16 knots | 797.0 MiB | 4.251 | | | 443 s |
| 4 bits with GPTQ | 73 | 777.5 MiB | 4.145 | 19.6 MiB (2.5%) | +0.022 +/- 0.014 nats | 560 s (1.3x) |
| 4 bits with GPTQ | 67 | 775.3 MiB | 4.133 | 21.7 MiB (2.7%) | -0.015 +/- 0.016 nats | 1358 s at 4 threads |
| 4 bits with GPTQ | 35 | 765.8 MiB | 4.081 | 31.3 MiB (3.9%) | +0.008 +/- 0.018 nats | 1701 s (3.8x) |
| 5 bits with GPTQ | float16 knots | 981.0 MiB | 5.251 | | | 496 s |
| 5 bits with GPTQ | 73 | 961.5 MiB | 5.144 | 19.6 MiB (2.0%) | +0.009 +/- 0.007 nats | 605 s (1.2x) |
| 5 bits with GPTQ | 67 | 959.3 MiB | 5.133 | 21.7 MiB (2.2%) | -0.006 +/- 0.007 nats | 604 s (1.2x) |
| 5 bits with GPTQ | 35 | 949.8 MiB | 5.081 | 31.3 MiB (3.2%) | +0.004 +/- 0.010 nats | 1680 s (3.4x) |

- **67 and 73 are within noise of float16 knots at every width**, nearest rounding and GPTQ alike:
  nothing in the grid reaches two standard errors. With nearest rounding they save 1.7 to 3.5% of
  an archive, 21.7 and 19.6 MiB on the 1.5B, for 1.6 to 2.0 times the encode; with GPTQ, whose
  calibration is the same whatever the curve, for 1.2 to 1.3 times.
- **35 saves half again what 67 does**, 31.3 MiB on the 1.5B, 2.7 to 5.1% of an archive, and
  pays twice. Its fit over 1,024 curves runs in NumPy, a thread at a time, where 67's and 73's
  over 64 are cheap: 7 to 11 times the encode with nearest rounding, 3.4 to 3.8 with GPTQ. And a
  tensor needs as many pages as the record has curves: the 1.5B's `k_proj` and `v_proj`, 384
  pages each, are under 1,024, so at 35 fifty-six of its 196 page-coded tensors keep their
  float16 knots, where at 67 and 73 none do.
- **What the model does not show is not shown to be nothing.** 67 at 4 bits and 35 at 6 bits,
  both with nearest rounding, each estimate +0.010 nats at 1.5 standard errors; 73 with GPTQ at
  4 bits, +0.022 at 1.6. At 3 bits every record measures better than float16 knots. Eight
  passages cannot tell a cost of 0.01 nats, one percent of perplexity, from none, and the
  per-tensor costs above, measured on every page, are real.

**The test 35 was held for.** The 35-bit record is offered only if, at 4, 5 and 6 bits, its paired
NLL against the float16-knot archive of the same width is within two standard errors of zero, the
way the README reads every other difference. It was, at each of the three, and `assemble` runs the
test again into `_meta.gate_35`. It passed at each of the three: +0.010 +/- 0.020, +0.008 +/- 0.012
and +0.010 +/- 0.007 nats. Whether 35 costs a hundredth of a nat is a question eight passages
cannot answer, as the last point above says.

## How it was built

Each phase a commit on the branch `curve-record` that left the suite green.

1. The record as pure functions in `src/waeq/codecs/curve_record.py`: the fit, the packing and the
   unpacking, the records' widths. `tests/test_curve_record.py` holds it to the layout by hand,
   to the exactness of the products, to the same bytes under thread counts and chunkings, and to
   the conditions of the fallback.
2. A second implementation of the format, written from this document alone:
   `tests/curve_record_oracle.py`, in exact rational arithmetic. It disagreed with the first on
   the edges the document had left open, and settled them: the rulings above are the ones both now
   keep. `tests/data/curve_record_golden.json` holds 211 golden pages with their tables, and
   `tests/test_curve_record_golden.py` holds the production module to them, knot for knot.
3. The codecs: encode and decode, the paths that fit pages in chunks, error compensation's
   quantizer, the configuration and the manifest, the command line and the bit plans, and the
   loader keeping the record from the Rust module.
4. The compute shaders and the Godot example: the third implementation of the decoder, held to
   the same golden pages in `tests/test_shader.py`, to a record the real codec encoded, and to
   torch through a model whose every matrix takes records, on every Vulkan device the host opens.
5. `benchmarks/bench_curve_record.py` and its results, the numbers of the section before this one.
6. WoEQ, on the branch `record-hip`. Its HIP kernels rebuild a page's knots from its record in the
   kernel, so a `--curve-record` archive of the 1.5B runs on the GPU with nothing re-encoded and
   every tensor to the bit; its CPU decoder expands a blob's records once and goes on as with
   stored knots, held to waeq's decoder's bits on the golden pages and on twelve tensors of the
   same archive; and its Python module says so with `reads_curve_records`, which this package's
   loader asks. The FP8 output dtypes touch `decode.rs` too, so the order the two land in is to be
   chosen.
