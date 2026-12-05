# Entropy-coded levels: the plan

**Status:** 2026-12-05. Phases 1 and 2 are done, as commits on the branch `entropy-levels`; the
other phases are not started. The decisions below stand as recommended. Each phase is a commit
on that branch, leaves the suite green, and leaves every archive that does not ask for the new
codec byte for byte what it is today.

## The idea in one paragraph

Today a page stores a quantile curve and a fixed-width coordinate per weight: 4 bits whichever
weight it is. The new page codec stores each page's RMS scale, a uniform grid of levels in units
of that scale, and the level index **entropy-coded**: the levels near zero, where most weights
sit, get short codes and the rare levels in the tails get long ones. The codec can then afford
more levels than `2^bits` in the middle. Nothing is new in principle (it is textbook
entropy-constrained scalar quantization); it is the operating point the README's "ceiling for
scalar quantization" line does not cover, because that ceiling is for fixed-width codes.

## What was measured

An in-memory harness on Qwen2.5-1.5B-Instruct: each scheme replaced the weights in memory and
the eight benchmark passages were scored with `bench_full_model`'s paired statistic. The shipped
arms reproduced the README to three decimals, so the harness stands in for the archive pipeline.
No archive was written and no decoder was built, which is why Phase 4 measures it again.

Nats against the source model; lower is better. Errors are one standard error of the paired
per-token difference.

| Bits/param | Shipped: dNLL, perplexity | Entropy-coded: dNLL, perplexity | Difference, paired | Passages improved |
|---|---|---|---:|---|
| 3.25 | +0.703, x2.02 | +0.371, x1.45 | -0.333 +/- 0.044 | 8 of 8 |
| 4.25 | +0.206, x1.23 | +0.123, x1.13 | -0.083 +/- 0.026 | 7 of 8 |
| 5.25 | +0.061, x1.06 | +0.026, x1.03 | -0.035 +/- 0.014 | 4 of 8 (marginal) |
| 6 | +0.010 | +0.011 (at 6.03) | 0.000 +/- 0.008 | noise |

With GPTQ on top (`--compensate gptq`, the benchmark's WikiText calibration):

| Bits/param | Shipped + GPTQ | Entropy-coded + GPTQ |
|---|---|---|
| 3.25 | +0.676, x1.97 | +0.227, x1.26 |
| 4.25 | +0.139, x1.15 | +0.088, x1.09 |

(The entropy-coded columns there are 3.258 and 4.252 bits/param: GPTQ moves the rate a little.)

Three more facts that shape the plan:

- **The gain is a rate gain.** Shipped 4-bit quality arrives at 3.78 bits/param (measured against
  it: -0.015 +/- 0.029, no difference) and 5-bit quality at 4.53 (+0.007 +/- 0.016). The rate is
  a continuous knob, which is why fractional targets are in Phase 2 and not left for later.
- **GPTQ helps more on these levels than on the shipped ones** (-0.144 at 3.25 bits/param against
  no difference measured on the shipped 3-bit levels). The two levers are independent: one
  changes the levels, the other chooses among them.
- **Exceptions are a null** on both level sets (the largest 1% kept exactly: -0.002 +/- 0.006 on
  the shipped 4-bit levels), and entropy coding alone at the same size beats them. Not planned.

Measured on the 1.5B only. The 32B, the MoE models and the hybrid 9B are unmeasured (Phase 7).

## The format

A page-coded tensor, stored as blob `entropy_levels`. It slots in wherever `spline_quantile`
slots in today: as a `hybrid` keyframe codec (the default pipeline, at any `trajectory_ratio`,
with or without `ghost_knots` and `pin_ends`) or as a standalone tensor codec.

| Array | dtype | Holds |
|---|---|---|
| `scale` | float16, one per page | the page's RMS |
| `centroids` | float32, one per cell | the mean unit value of each cell |
| `code_lengths` | uint8, one per cell | the Huffman code length of each cell (0: a cell nothing falls in) |
| `stream` | uint8 | the codes, most significant bit first |
| `segment_offsets` | uint32, one per segment | where each segment starts in `stream` |

Meta: `page_size`, `num_pages`, `pad`, `first_cell` (the cell index of the lowest level, which can
be negative), `pages_per_segment`, `mean_code_bits` (the rate actually achieved).

Encoding a tensor:

1. Cut it into pages of 512 as every page codec does; `scale` is each page's RMS in float16.
2. Divide by the scale. One step for the whole tensor, in these units, chosen so that the mean
   Huffman code length hits the target rate (a bisection, encoder side only).
3. A weight's cell is `floor(unit / step)`. `centroids` are the mean unit value of each cell.
4. One Huffman table per tensor, canonical: codes assigned shortest first, then by cell number.
5. The stream is cut into **byte-aligned segments of 64 pages** (32,768 weights, about 13.8 KB at
   4.25 bits), each decodable on its own.

Decoding: `centroids[cell] * scale`, one float32 multiply, then the cast to the output dtype.
No curve to evaluate, so Python and Rust should agree bit for bit by construction.

Rules that need writing down once, here, because both languages must agree:

- **A page whose RMS is zero** (or underflows float16) is stored with `scale` 0 and every weight
  in cell 0. It decodes to exactly 0.
- **A weight pushed outside the cells by GPTQ** is clamped to the last cell.
- **The stream's last byte is padded with zero bits**; the decoder reads `num_pages * page_size`
  symbols per segment and ignores the rest.
- **A lone used level takes one bit.** A code length of 0 is how the table says a cell is unused,
  so a level that is the only one used cannot also have length 0: the decoder, holding only the
  lengths, could not tell a constant tensor from an empty one. It costs 1 bit a weight, and only
  for a tensor whose weights are all one value (an all-zero matrix of 1536 by 1536 takes 288 KB).
- **The rate knob.** `bits` is the target mean code length in bits per weight, so `--bits 4`
  gives 4.03 bits/param once the scales are counted. A float field, `code_bits`, overrides it
  for anything between the widths (4.219 gives the 4.25 of the table above). It is written to the
  manifest only when set, as `ghost_knots` is, so the 26 default manifest keys stay what they are.

**Why segments and not one stream per tensor:** WoEQ's threads split a tensor into page chunks
that are each decoded on their own, its Python module's `decode_into_many` relies on that, and a
single Huffman stream can only be read from its start. Segments keep every existing parallel
path. They also make a Python decoder possible without a loop over a billion symbols: all the
segments of a tensor can be decoded in lockstep, one vectorized step per symbol position.

## Decisions to make before Phase 1

| Decision | Options | Recommendation |
|---|---|---|
| Entropy coder | canonical Huffman; interleaved rANS | Huffman. Simplest to specify, the rates in the table are already Huffman rates (its small redundancy is included), and a decoder is a page of code. rANS is faster with SIMD and a little tighter; it is the upgrade if the speed gate in Phase 5 is missed, and it is the reason nothing is published before that gate |
| Name | `entropy_levels` (coder-agnostic) | `entropy_levels` |
| GPU path | out of scope for now; required from the start | Out of scope. WoEQ's HIP kernels multiply straight out of fixed-width coordinates, so they cannot read these pages; until a kernel decodes them, archives meant for the GPU stay on `spline_quantile` |
| Default | keep `spline_quantile` the default | Keep it. The new codec is opt-in until it is measured at scale |

## Phases

Sizes are relative: S is an afternoon, M is a few sessions, L is open-ended.

### Phase 1: the coder and the rate search as pure functions (S). Done

Nothing in the package uses it yet.

- New `src/waeq/entropy.py`: `huffman_lengths(counts)`, `mean_bits(lengths, counts)`,
  `canonical_order(lengths)`, `canonical_codes(lengths)`, `canonical_table(lengths)`,
  `encode_stream(symbols, codes, lengths)`, `decode_stream(data, table, count)`,
  `segment_offsets(lengths)`, `cell_counts(unit, step)`, `find_step(unit, target_bits)`.
- New `tests/test_entropy.py`, 38 tests: the code lengths are as short as any prefix code's
  (against a brute force over every tree, for small alphabets); the Kraft sum is exactly 1;
  encode then decode returns the symbols on random and skewed data, and the decoder reads what an
  independent bit-by-bit reader reads, on random bytes too; the stream takes exactly the code
  lengths in bytes and pads with zeros; a stream that ends early is refused by name;
  `find_step` lands on the finest grid within its target, brackets it from both sides of a step
  of 1, and stops where no grid can do better.
- What the tests settled: a lone used level takes one bit (see the rules above).
- What it costs, on one thread of the dev machine: `find_step` makes about 36 passes over a
  tensor's values, 0.3 s for a 1536 by 1536 matrix and 2 s for a 1536 by 8960 one, so about
  2.5 minutes for the whole 1.5B unless tensors are searched in parallel. The stream encoder
  runs at 25 M weights/s. The decoder is deliberately the plain one, 2.6 M weights/s (ten minutes
  for the 1.5B), fine for tests and too slow to load a model with.

Done when `PYTHONPATH=src python3 -m pytest tests/test_entropy.py -q` is green and `git diff`
touches only those two files. (It was: 38 passed, the whole suite 314 passed and 5 skipped.)

### Phase 2: the codec in Python, read and write (M). Done

- New `src/waeq/codecs/entropy_levels.py`: `encode_entropy_levels` and `decode_entropy_levels`,
  in the format above. Registered in `TENSOR_CODECS`, `_HYBRID_SUB_CODECS`, the runtime's
  `_PAGE_DECODERS` and the encoder's page dispatch; `--hybrid-sub-codec entropy_levels` and
  `--code-bits` on the command line; two presets in `waeq bench`. `CodecConfig.code_bits` is
  recorded only when set, so the 26 default manifest keys are what they were.
- Tests: `tests/test_entropy_levels.py` (18 cases) and one each in the container, the command-line and
  the entropy test files. A reader written from the format alone holds the decoder to the
  definition, and the blob is checked against it: each page's float16 RMS, every weight's cell,
  each cell's mean, a code exactly where a weight falls, the segments. On Gaussian data, at the
  size of a 4-bit archive the codec reconstructs 3.7 dB better than the shipped one. A page of
  zeros comes back as zeros, and a tensor of one value takes one bit a weight. An identity
  trajectory over it is the tensors page-coded one by one; a fitted one carries it, and
  `ghost_knots` with `pin_ends` still free the end layers (22 and 27 dB against 8 and 12). An
  archive round-trips through the container; the weight the runtime hands a layer is the codec's
  to the bit; a WoEQ that does not know the codec opens the archive and leaves its tensors to
  Python; `encode`, `inspect`, `generate`, `eval` and `verify` run from the command line.
- What it settled: a cell nothing falls in takes its midpoint, so the table of cells stays finite
  and monotone. The decoder is the plain one of Phase 1: speed was left to Rust and HIP, and no
  vectorized Python decoder was written.
- Measured on Qwen2.5-1.5B-Instruct, with WoEQ off the path. The archive is 757 MiB at 4.034
  bits/param (the shipped 4-bit archive is 797 MiB at 4.25), every one of the 197 page-coded
  tensors at the 4.000 code bits asked for. The encode takes 14 minutes, most of it the encoder's
  metrics pass decoding every tensor in Python (`--skip-metrics` leaves it out). A cold load
  takes 0.2 s and the first token 635 s: the plain reader decodes the 1.5B once, at 2.84 M
  weights a second. After that the weights are cached and it generates at 12.5 tokens a second,
  at a peak of 8.1 GiB.

Done when CI is green; `waeq encode SRC out.waeq --hybrid-sub-codec entropy_levels --bits 4`
followed by `waeq generate` runs end to end **without** WoEQ installed; the archive is 4.03
bits/param plus tables; and the time to load the 1.5B through `decoder="python"` is written
down. (It was: the suite green with and without WoEQ's module, 340 passed with it on the path.)

### Phase 3: GPTQ on the new levels (S to M)

- `src/waeq/compensate.py`: a `UniformQuantizer` beside `PageQuantizer` with the same four
  methods `gptq_indices` calls (`assign`, `value`, `page_ids_for_column`, `page_ids_all`);
  `COMPENSATED_PAGE_CODECS` gains the codec; `Compensator.page_kwargs` picks the quantizer by
  page codec. No new calibration code: the Hessian cache is reused as it is.
- The encoder computes the code table from the indices it is given, and records the rate it
  achieved (GPTQ moves it a little: 4.252 against 4.250 bits/param in the harness).
- Tests in `tests/test_compensate.py`: `assign` against a brute-force nearest cell; clamp at the
  end cells; an archive encoded with `--compensate gptq` decodes to the indices GPTQ chose.

Done when CI is green and the encode of the 1.5B with compensation runs through the new codec.

### Phase 4: measure it through the real pipeline, and write it down (M)

- `benchmarks/bench_full_model.py`: `entropy` configs at code lengths 3, 4, 4.219 and 5, and
  the 3.219 and 4.219 ones with GPTQ, next to the existing arms of the same size.
- `results/`: the JSON, with the command recorded as the other results do.
- README: one collapsible subsection under Results with the paired table; the "No entropy
  coding" bullet under Limitations replaced by what is true then; the page-codec table in "What
  equation means here" gains a row. RESEARCH_LOG: a session entry. Version 0.9.0.

With the Python decoder at about nine minutes a model (Phase 2), each archive here costs about
that in evaluation; taking Phase 5 first makes it seconds.

Done when the numbers through archives agree with the harness within its standard errors, or the
difference is understood and written down.

### Phase 5: WoEQ reads it (M to L)

- New `src/huffman.rs` in WoEQ: a bit reader and the canonical code table.
- `src/decode.rs`: `supports()` and `decode_blob_into()` learn the codec; segments spread over
  threads through `src/parallel.rs`; the cast through `src/convert.rs`.
- `tools/make_golden.py`: entropy-coded tensors added to `small.waeq` (several rates, a zero
  page, a tensor under one page, indices from compensation), golden files regenerated; CI then
  holds the Rust decoder to the Python one on x86-64 and arm64 as it does for the rest.
- In waeq: the parity test against the module where one is installed (the pattern of
  `tests/test_runtime_merged.py`).
- **Speed gate:** `benchmarks/bench_load` and `woeq bench` on the 1.5B and on a Flint sample,
  against the fixed-width path (5.4 G elements a second on one core today). The Huffman reader
  is sequential within a segment, so it will be slower per element; how much is the measurement.
  If it is more than about five times slower on one thread, decide here between a multi-symbol
  table, rANS, or accepting it, **before** any archive is published.

Done when `cargo test --release` is green with the new golden tensors; the timings are recorded;
and the WoEQ build installed before this phase lists the new tensors in `unsupported`, so waeq's
`decoder="auto"` falls back to Python for them rather than failing (Phase 2 checked the installed
build: it lists the seven trajectories and the embedding, and keeps the norms).

### Phase 6: every rate, everywhere (M)

- `waeq plan-bits` takes fractional widths for this codec: `_parse_widths` in `src/waeq/cli.py`,
  and `CURVE_BITS` and `bytes_for` in `src/waeq/bitplan.py`, which assume 0.25 bits of curve a
  weight (this codec spends 0.031 on scales plus its tables).
- The edge plan at fractional rates; per-tensor rates from the end-to-end probes, which the
  README found to be the only ranking that predicted perplexity.

### Phase 7: the large models (L)

The 32B in bf16 with `--residency disk_stream`, and Flint's stacked experts through
`decode_into_many` (which needs Phase 5). The 32B's 4-bit cost is only +0.066 nats, so expect a
smaller absolute gain there; this is the phase that says so with numbers.

### Later, optional

- The GPU path: a kernel that decodes a page's segment into shared memory before it multiplies,
  or indices expanded to a byte each in device memory (half the tokens a second, since that path
  is at the memory's limit).
- A Rust encoder for the codec (WoEQ's encodes only `hybrid` over `spline_quantile` today).
- rANS, if the speed gate asks for it.

## What no phase changes

The default codec; the container version (`WAEQ0001`; the arrays are typed byte blobs the
container already carries); the 26 default manifest keys; what WoEQ's Rust encoder writes.

An older waeq reading a new archive fails loudly on the unknown codec name. An older WoEQ lists
the tensors as unsupported, which is the graceful path.

## Risks

| Risk | Where it bites | Answer |
|---|---|---|
| Decode speed | load time, WoEQ's headline | the Phase 5 gate; two faster coder designs named |
| Python decode speed | users without WoEQ | segments allow the lockstep decode; measured in Phase 2 |
| The GPU kernels cannot read these pages | the `hip` feature | out of scope, stated in the README; GPU archives stay on `spline_quantile` |
| Measured on one small model | every claim at scale | Phase 7 before the README claims more than the 1.5B |
| float16 scale underflows on a near-zero page | exactness | the zero-page rule, tested in Phase 2 |
| The rate drifts under GPTQ | size accounting | the achieved rate is in the meta and the manifest |

## Where things are

- The page codec to mirror: `src/waeq/codecs/spline_quantile.py`.
- The lists that name the page codecs: see Phase 2.
- The harness's numbers came from scratch scripts outside the repository; Phase 4 reproduces
  them through archives, and `results/` is then the record.
