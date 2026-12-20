# Page curve records: the plan

**Status:** 2026-12-19. The format is fixed here. Nothing is built yet: the phases at the end are
the work, each a commit on the branch `curve-record` that leaves the suite green and leaves every
archive that does not ask for a record byte for byte what it is today.

## The idea in one paragraph

A page of `spline_quantile` stores its curve as eight float16 knots: 128 bits for 512 weights, 0.25
of the 4.25 bits a parameter of a 4-bit archive. The knots do not need the room. The float32 fit
scores the same as its float16 storing to 0.0001 dB at every width from 3 to 8 bits. And what a
curve costs by is the spacing between its levels: the same knot error (RMS 0.0045 of the page's
RMS) costs 0.04 dB with the weights assigned to the stored curve, and 1.34 dB with the indices of
the float16 curve kept, because a level that moves takes its cell's boundary with it. So a page's
record keeps what a curve needs and drops the rest. Its largest knot in float16 is the page's
scale and one of its two tails. The other tail is a share of it. The six inner knots are one of 64
curves fitted to the tensor, each with a small difference of its own. That is 67 or 73 bits a page.

## What was measured

A probe outside the repo, on 2026-12-19: five tensors of each of Qwen2.5-1.5B-Instruct,
Qwen3-0.6B and SmolLM2-360M (L14 `down_proj`, L26 `gate_proj`, L14 `q_proj`, L7 `o_proj` and 4,096
rows of the embedding), with the encoder's own fit. The curves and the steps were fitted on the
even pages and every page was scored on the odd ones, its weights assigned to the stored curve,
against the float16 curve of the same pages. The probe's arithmetic was float (float16 steps, a
tail in 255ths), where the format below rounds the steps to powers of two and the tail to 256ths;
the benchmark of phase 4 measures the format as specified.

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

| Record | Curves | Bits an inner knot | Bits a page | bits/param at 4-bit coordinates |
|---|---:|---:|---:|---:|
| 67 | 64 | 6 | 67 | 4.131 |
| 73 | 64 | 7 | 73 | 4.143 |
| 35 | 1024 | 0 | 35 | 4.068 |

67 and 73 are offered. 35 is built with them and is not offered until it passes the test in the
plan.

## Where it plugs in

- `CodecConfig.curve_record`: 0 for float16 knots (the default), or a record's width. It is in the
  archive's manifest only when it is not 0, so an archive that does not use it keeps the manifest
  it had.
- `waeq encode --curve-record {67,73}`, and `waeq plan-bits`, whose budget counts the curve at
  record_bits / 512 instead of `CURVE_BITS`.
- The page codecs: `spline_quantile` on its own and as the page codec of `hybrid`, where every
  basis tensor has the curves of its own pages; and `dct_block` where its curve is the PCHIP one.
  A Chebyshev curve has no knots to record and the option does nothing there.
- Error compensation: `PageQuantizer` fits the record and takes its levels from the decoded knots,
  so the coordinates GPTQ chooses are against the curve the archive will have.
- The decoders. This package unpacks the knots and goes on as today. The compute shaders compute
  a page's knots from its record where they read the float16 knots today. WoEQ's Rust decoder
  reads the record in a later phase: until then the loader keeps a record archive from the module,
  which goes by the codec's name and would look for `y_knots`, and decodes it here.

## The plan

1. The record as pure functions in `waeq/codecs/curve_record.py`: the fit, the packing and the
   unpacking, the records' widths, with tests for the layout by hand, the exactness of the
   products, the determinism under thread counts, and the conditions of the fallback.
2. The codecs: encode and decode, the paths that fit pages in chunks, error compensation's
   quantizer, the configuration and the manifest, the command line and the bit plans, and the
   loader keeping the record from the Rust module.
3. The shaders and the Godot example.
4. `benchmarks/bench_curve_record.py`: every record against float16 knots, per tensor and on the
   whole of Qwen2.5-1.5B-Instruct, at 3, 4, 5 and 6 bits with nearest rounding and at 4 and 5
   with GPTQ. Its results go to `results/`, and a table of the records goes in the README with
   what each saves and what each costs.
5. WoEQ, when its FP8 output dtypes have landed.

**The 35-bit record is offered (`--curve-record 35`, and a row in the README) only if, at 4, 5 and
6 bits, its paired NLL against the float16-knot archive of the same width is within two standard
errors of zero** on the benchmark's eight passages, the way the README reads every other
difference. Otherwise it stays built and unoffered, and the README says what it measured.

## What the metrics give someone choosing

For each record and width: bits a parameter and the archive's size; the tensor SNR against
float16 knots; the paired NLL against float16 knots with its standard error, the perplexity, the
logit cosine and the top-1 agreement against the source; the time to encode; and which decoders
read it.
