# Research log — weights-as-equations (`waeq`)

Diary style, chronological, newest entry last. Predictions are registered *before* the
experiment that tests them, and a predicted fail is logged as a finding, not scrubbed.

The project grew out of Rosemary Mercury's earlier [base9-quantization](https://github.com/auRose94/base9-quantization)
(K9) experiments on lossless coding of quantized weights; only the sessions about
weights-as-equations are kept here, with the references to that project's pipeline removed.

## Session 1 — 2026-10-07 — the pilot question: "is TinyStories already an equation?"

New project, spun off from the earlier lossless-coding work once that
pipeline worked well. New idea:
skip "carry the weight data at all" — represent weights as a small coefficient
table over **fixed analytic basis functions**; GPU synthesizes weight buffers at
load/run time from the variables. Pilot model: stories260K (293k params, Llama-2
style, GQA, SwiGLU, SP-512 tokenizer; trained val loss 1.2968 = ppl 3.66, our
calibration target for the from-scratch forward).

Environment: venv-baselines (torch 2.14.0 CUDA, py 3.14), RTX 5060 Ti 16 GB
(driver healthy again after the exp14 reboot; 54 MiB desktop usage). Data in
`data/`: stories260K.pt (1.06 MB), tok512.model, TinyStories-valid.txt 19.4 MB.

**Pre-registered predictions (written before any analysis ran):**

- **P1 (structure in analytic basis).** For ≥ 80% of 2-D weight matrices, the
  top 10% of DCT-II coefficients (by |·|) hold ≥ 90% of the coefficient energy;
  and real matrices concentrate ≥ 3× tighter than shape-matched iid-Gaussian
  controls (mean top-10% share real/control ≥ 3).
- **P2 (low rank).** SVD rank holding 99% of energy is ≤ 50% of min-dim for
  ≥ 80% of matrices; iid controls meet that for < 20%.
- **P3 (quality/size).** An equation model (DCT-truncate + per-coefficient
  uniform quantization, raw bit accounting — no entropy coding credited) holds
  val loss within +10% relative (paired windows) at ≤ 6 b/p, and within +30% at
  ≤ 4 b/p.
- **P4 (generation).** Samples from an equation-model at the P3 point remain
  TinyStories-coherent (artifact shown side-by-side with fp32).
- **P5 (GPU synthesis).** Weight buffers synthesized **on device** from the
  coefficient tables + formula-built basis match CPU reconstruction within fp32
  tolerance (max|Δ| < 2e-4), no weight tensor ever loaded from disk; a story is
  sampled end-to-end from synthesized weights.

Failure of any Pi is logged as a finding, not scrubbed.

### Session 1 results (2026-10-07, after eq0/eq1/eq2/eq3/eq4 runs)

Methodological fight first (worth remembering): the first eq1 run scored
fp32-anchor loss 6.46 and every debug looked like RoPE/tokenizer problems.
Actually a plain **residual-stream bug** in my forward — `h = rmsnorm(h, …)`
rebinds `h`, so residuals added to the *normed* stream (double-norming). The
llama2.c reference (karpathy's own model.py on this checkpoint) was the gold
standard all along: it reproduces the readme's greedy "girl named Lily" text
bit-for-bit and my corrected forward matches its logits to 6e-5. Two more
prep facts learned: llama2.c **ties** tok_embeddings to output.weight (the
260K in the name = unique params 260,032; the checkpoint's tok_embeddings
copy is a stale duplicate), and training prep is **BOS-only, no EOS**. My
val-loss anchor lands at 1.9726 on my windows (ckpt's own best_val_loss
1.2968 was on its own split/prep — different corpus slice; paired deltas are
unaffected, a lesson carried over from the earlier project).

**Verdicts:**

- **P1 FAIL (finding).** Top-10% |DCT| energy share: 0.43–0.61 across the
  transformer body (iid control ≈ 0.44); only embeddings concentrate (0.82).
  Weight matrices are NOT smooth-in-index-space: the fixed analytic basis has
  almost no energy advantage on this model.
- **P2 PASS (but a trap).** rank@99% energy = 0.9–2.9% of min-dim on every
  matrix (controls 0.77–0.98) — a dominant rank-1 direction (outlier-dim
  structure). The trap: keeping that energy does NOT keep the function —
  svd-r quality below. Energy concentration ≠ functional compression.
- **P3 FAIL (finding).** Paired val loss at 384×512 windows (fp32 anchor
  1.9726): uniform quant 8 b/p → +0.4%, 7 → +2.0%, 6 → +4.2%, 5 → +26%,
  4 → 2.25×; cliff between 4 and 5 b/p. ALL fixed-basis equation schemes fail:
  svd-r never better than 6.20 (even r=32, 12.6 b/p = 3.1×); dct-rect best
  5.76 @ 0.12 b/p (2.9×); dct-topk 6.04 @ 8.65 b/p (3.1×). Attribution: at
  f=0.05, b=23 vs b=8 identical (7.50 vs 7.52) → truncation, not coefficient
  precision, is the killer. Machinery control: dct-topk f=1.0, b=8 → 2.0187
  (+2.3%), i.e. the DCT pipeline itself is sound; truncation loss is real
  functional sensitivity. Non-monotone loss vs f (e.g. f=0.02→6.92 vs
  f=0.05→7.52) = added (recon-accurate!) coefficients hurting function.
- **P4 FAIL-vacuous (as pre-registered the P3 point does not exist).** At the
  tested equation points, samples are garbage bytes; the non-equation
  uniform-6 point samples coherent stories (results/eq2_samples.md).
- **P5 PASS.** GPU synthesis: 79.3 KB of variables (0.08× fp32) + DCT basis
  built on device from cosine formulas → all weight buffers synthesized in
  80 ms, max|Δ| vs CPU recon 1.53e-5 (< 2e-4); eval from synthesized buffers
  matches eq1 exactly (7.5189); end-to-end story sampled from weights that
  were never stored or loaded as data. Uniform-6 path: 260.9 KB variables
  (0.25× fp32; int8-padded, sub-byte packing left for later), loss
  2.0548, coherent story. (eq4_verdicts.json)
- **eq3 scoping (RQ3):** per-matrix INR/MLP fields, weight-L2 fit, H∈{16,64}:
  rel-L2 0.49–0.92; DCT at matched bytes wins 3 of 4. Naive learned fields do
  not beat fixed bases on weight-space error. ⇒ RQ3 needs **functional
  fitting** (optimize variable table against val loss / distillation, NeRN
  style) or structure discovery, not weight-space L2 fits.

**Session-1 conclusion.** The machinery of "weights as equations synthesized
on GPU from variables" works (P5), but on stories260K the *representations* do
not yet earn their keep: plain uniform quantization (with lossless entropy
coding on top) is the only scheme that preserves quality at reduced size, and fixed analytic
bases truncate function even where they concentrate energy. Next: functional
fitting of the variable table (RQ3), Triton fused matmul-synthesis (RQ2b),
and a fused coefficient-stream entropy coder (RQ4).

Debug scripts from the session (forward bug hunt) archived in
`experiments/_debug_archive/`; the log above preserves the findings.

## Session 24 — 2026-12-02 — waeq: equations as quantization on real checkpoints (1.5B to 321B), the x-axis hash oracle, and virtual pages

**A. What was registered before what.** Exactly one prediction in this session
was pre-registered, and it was Rose's, for the virtual-page experiment (section
F): extrapolation will not stay coherent; interpolation might be interesting;
only trajectory codecs can benefit. Everything else here was exploratory and is
written up post hoc. The questions were Rose's: which configs are best (her
guess: the hybrids, 6-bit for quality); can the weaker codec types be improved
rather than dropped; where do the pages really sit on x (her guess: evenly
spaced, which would make a usable "does it match the source" heuristic); and
can the model be run on pages that do not exist. Every model in this session is
a real HuggingFace checkpoint, run on CPU in float32 (the host ROCm stack
segfaults on host-to-device copies; 32B in bf16).

**B. Page codecs at the tensor level: the curve matters at 6 bits, nothing else
does.** Five tensors from four models (results/v2_tensor_codecs.json), SNR in dB
against the source as read:

| tensor | 4-bit v1 / v2 PCHIP / v2 DCT | 6-bit v1 / v2 PCHIP / v2 DCT / v3 DCT |
|---|---|---|
| Qwen2.5-1.5B L14 down_proj | 19.28 / 19.22 / 19.96 | 29.33 / 31.13 / 31.45 / 31.91 |
| Qwen3.5-9B L15 down_proj | 19.72 / 19.67 / 19.98 | 30.85 / 31.64 / 31.49 / 31.94 |
| GLM-4.5-Air L20 q_proj | 19.95 / 19.91 / 19.99 | 31.43 / 31.91 / 31.51 / 31.95 |
| GLM-5.3-Flash L20 o_proj | 19.49 / 19.46 / 19.83 | 31.36 / 32.20 / 31.26 / 31.77 |
| GLM-5.3-Flash L20 expert 0 down_proj | 19.77 / 19.72 / 20.00 | 31.30 / 31.97 / 31.51 / 31.95 |

(1) **v1's 6-bit failure is a curve failure.** One degree-7 polynomial cannot
carry the steep tails of a 64-level codebook: 29.33 dB and max error 0.21 on
the heavy-tailed 1.5B tensor. An 8-knot monotone PCHIP through the same
Lloyd-Max centroids (v2 `spline_quantile`) fixes it: 31.13 dB, max error 0.021.
(2) **The block DCT Gaussianizes and nothing more.** Every frequency role of a
16x16 block DCT of these tensors has std 0.99-1.01x the weight std and kurtosis
3.1-3.7 (the weights themselves: 3.2-5.3). The weights are white; there is no
transform-coding gain. The DCT helps exactly the heavy-tailed tensors (1.5B:
+0.78 dB over plain PCHIP at 6 bits) and costs a little on near-Gaussian ones
(GLM-5.3-Flash o_proj: -0.43 dB). (3) **v3 = block DCT with the PCHIP curve**
(`dct_block`, `dct_curve="auto"`): +0.44 to +0.51 dB over the v2 DCT at equal
rate on all five tensors, smallest max error everywhere (0.002-0.004: 8-51x
below v1, 2-5x below v2 PCHIP), and best-or-within-0.05-dB on four of five. Below
6 bits the curve choice is irrelevant (<= 0.04 dB), so auto picks Chebyshev
there. (4) **The ceiling.** 31.91 dB is the Lloyd-Max optimum for 64-level
quantization of a unit Gaussian (computed by Lloyd iteration to convergence;
20.22 dB at 16 levels, 26.01 at 32, 37.86 at 128). At 6 bits every tensor sits
within 0.6 dB of it; at 4 bits every codec sits at 19.2-20.0 dB against a 20.22
dB bound. The page equation is done as a scalar quantizer.

**C. Nulls at the tensor level (all measured, none kept as defaults).**
Frequency-role-major DCT pages (all DCs in one page, then all (0,1)s, ...):
motivated by (2) before (2) was measured; with the PCHIP curve it is level to
-0.21 dB against block-row pages, and it falls apart (-1.2 dB) on a synthetic
tensor whose row variances alternate, because block-row pages then stay
homogeneous and role-major pages do not. 2D Walsh-Hadamard blocks instead of
the DCT: level with PCHIP (31.06 vs 31.13), bad with Chebyshev (29.2). PCHIP
knot placement (Chebyshev-Lobatto, tail-heavy |t|^0.6, |t|^0.4): level to -0.08
dB at 6 bits. 16 knots instead of 8: +0.13 to +0.19 dB for +0.25 bits/param.
Entropy coding of the raw coordinates: a Gaussian Lloyd-Max index has 3.765 bits
of entropy at 4 bits and 5.709 at 6, so a range coder buys 4-6%, not the
20-40% the first draft guessed. Weighted least-squares Chebyshev fits:
+/-0.03 dB, removed. Block size 8 vs 16 vs 32: <= 0.09 dB.

**D. Full models, paired dNLL against the source over 1,006 tokens.**

Qwen2.5-1.5B-Instruct (source NLL 1.3210, PPL 3.747):

| config | archive | b/p | PPL | dNLL vs source | logit cos | top-1 |
|---|---|---|---|---|---|---|
| v1 hybrid Chebyshev 4-bit | 797.0 MB | 4.25 | 4.5201 | +0.188 +/- 0.028 | 0.9274 | 81.7% |
| v2 hybrid PCHIP 4-bit | 797.0 MB | 4.25 | 4.6029 | +0.206 +/- 0.028 | 0.9247 | 80.8% |
| v2 hybrid block-DCT 4-bit | 797.0 MB | 4.25 | 4.4946 | +0.182 +/- 0.031 | 0.9319 | 80.4% |
| v2 hybrid PCHIP 5-bit | 981.0 MB | 5.25 | 3.9808 | +0.061 +/- 0.015 | 0.9793 | 88.2% |
| v2 hybrid block-DCT 5-bit | 981.1 MB | 5.25 | 3.9001 | +0.040 +/- 0.014 | 0.9816 | 89.2% |
| v1 hybrid Chebyshev 6-bit | 1165.0 MB | 6.25 | 3.9376 | +0.050 +/- 0.014 | 0.9833 | 90.0% |
| v2 hybrid PCHIP 6-bit | 1165.1 MB | 6.25 | 3.7863 | +0.010 +/- 0.008 | 0.9934 | 93.0% |
| v2 hybrid block-DCT 6-bit | 1165.0 MB | 6.25 | 3.8312 | +0.022 +/- 0.009 | 0.9942 | 95.0% |
| v3 hybrid block-DCT 6-bit | 1165.1 MB | 6.25 | 3.8380 | +0.024 +/- 0.007 | 0.9940 | 94.9% |

Paired codec-vs-codec: PCHIP 6-bit minus Chebyshev 6-bit -0.039 +/- 0.014
(2.8 sigma); block-DCT 6-bit minus Chebyshev 6-bit -0.027 +/- 0.012 (2.4
sigma); at 4-bit every pair is within one sigma. **At 4 bits this model does not
care which page codec it has** (+0.18 to +0.21 nats, PPL x1.2, round-to-nearest
quality) even though the DCT is up to 0.68 dB ahead in tensor SNR. **At 6 bits
v2 beat v1 measurably, and v3's extra +0.45 dB over v2 changed nothing**
(v3 minus v2 DCT: +0.002 +/- 0.009; v3 minus v2 PCHIP: +0.014 +/- 0.011). 5-bit
sits where its rate should put it: +0.04 to +0.06 nats at 5.25 bits (PCHIP 5-bit
minus PCHIP 6-bit: +0.050 +/- 0.016; PCHIP 4-bit minus PCHIP 5-bit: +0.145 +/-
0.025). A first pass on 250 tokens had ranked the DCT "best"
at 4-bit; with 1,006 tokens and paired errors that ranking disappeared, which
is why the eval set was extended before any conclusion was drawn.

Qwen2.5-32B (bf16 on CPU, payload streamed from disk; source NLL 1.0937, PPL 2.9854;
results/v2_full_model_qwen25-32b.json):

| config | archive | b/p | PPL | dNLL vs source | logit cos | top-1 |
|---|---|---|---|---|---|---|
| v1 hybrid Chebyshev 4-bit | 16.23 GiB | 4.25 | 3.3322 | +0.110 +/- 0.018 | 0.9741 | 82.5% |
| v2 hybrid PCHIP 4-bit | 16.23 GiB | 4.25 | 3.1899 | +0.066 +/- 0.015 | 0.9741 | 83.5% |
| v2 hybrid block-DCT 4-bit | 16.23 GiB | 4.25 | 3.1421 | +0.051 +/- 0.013 | 0.9773 | 85.9% |
| v2 hybrid PCHIP 6-bit | 23.85 GiB | 6.25 | 2.9995 | +0.005 +/- 0.004 | 0.9981 | 96.1% |

Paired: block-DCT 4-bit minus Chebyshev 4-bit -0.059 +/- 0.018 (3.3 sigma); PCHIP
4-bit minus Chebyshev 4-bit -0.044 +/- 0.012 (3.6 sigma); block-DCT 4-bit minus PCHIP
4-bit -0.015 +/- 0.015 (1.0 sigma); PCHIP 6-bit minus block-DCT 4-bit -0.046 +/-
0.013. **The 6-bit hybrid is indistinguishable from the source at 32B** (perplexity
0.5% higher) at 2.56x smaller. **4-bit costs about half of what it costs at 1.5B,
and here both second-version codecs beat the first-version curve** (3.3-3.6 sigma)
while being indistinguishable from each other. A first reading of the DCT row alone
blamed outlier weights, because the DCT's worst-case error is 3-5x smaller; the PCHIP
control killed that reading (PCHIP has the same worst-case error as v1 at 4 bits and
still wins), and the three codecs are within 0.7 dB of tensor SNR, so the mechanism
is measured but not identified. Encodes took 12-24 min per archive on CPU; evaluation
about 3 min per archive.

**E. GLM-5.3-Flash, 321B MoE: census and a subset encode.** The checkpoint
holds 321.3B parameters in 38,770 tensors, 305.8 GiB on disk: routed experts
311.65B (37,152 tensors, blockwise FP8, 290.3 GiB), dense language-model
weights 7.84B (1,269 tensors, 12.0 GiB), embeddings and lm_head 1.27B (2.4
GiB), vision tower 0.56B (1.0 GiB). Grouping by (role, shape) yields 900
trajectory groups (864 of them expert groups) and 699 standalone tensors, so
the archive format takes it; the runtime does not (multimodal MoE), and a full
encode would hold 159-234 GiB of payload in RAM while writing and take several
CPU-hours (the writer keeps every chunk until finalize). Encoded instead:
the dense part plus 8 experts per layer (indices 0, 36, ..., 252), 2,650 tensors
and 18.33B parameters. Results (results/v2_glm53-flash_subset.json):
6-bit PCHIP hybrid 13.34 GiB of payload at 6.251 bits/param, 2.56x smaller than
the FP16-equivalent size and 1.76x smaller than the bytes actually on disk
(1,831 s); 4-bit block-DCT hybrid 9.08 GiB at 4.256 bits/param, 3.76x and 2.59x
(1,342 s). At those rates the whole model projects to 233.8 GiB and 159.2 GiB
against a 305.8 GiB release. Equations-as-quantization
is a constant-factor size reduction; it does not change the order of magnitude,
because the entropy of trained weights is what it is.

**F. The x axis.** Rose's hypothesis: the pages sit at evenly spaced x, and a
search that recovers each page's x could serve as a "does the archive match the
source" check. Tested on four models, three groups each (15 pages per model;
results/v2_xaxis_*.json), by a continuous L2 search for the x that best
reconstructs a real page plus an fp16 SHA-256 oracle on the result. **Every
lossless page is recovered at its own integer x** (max |delta x| < 1e-4) with a
bit-exact hash on all 60 checks; at 6 bits the best-fit x moves by <= 0.0003
pages. The heuristic works as proposed: `calibrate_trajectory_x_spots()` returns
the recovered x and the hash match per page. **The spacing is even in x and
uneven in weight space:** step-length CV 0.03-0.13, adjacent-page cosine within
+/-0.01 (the pages are nearly orthogonal), and arc-length re-spacing buys
+0.02 to +0.34 dB at K/L = 0.75 (less at smaller K) against uniform spacing: a
null. A first scan of GLM-5.3-Flash had reported CV 1.003; that run mixed BF16
and raw FP8 tensors of two different shapes in one group and was discarded.
Depth coding alone (`layer_spline`, K/L = 0.75 / 0.5 / 0.25) lands at 6 / 3 /
1.2 dB on every model, which is exactly the floor for keeping K of L unrelated
pages: trained weights carry no cross-layer smoothness to exploit. A virtual
page halfway between two real ones has cosine 0.69-0.70 with each neighbour
(straight-mix reference for two orthogonal pages: 0.707). Extrapolated pages
leave the data immediately: half a page past the last one, a spline-extrapolated
page has norm 1.75-2.20x the last page's; a Chebyshev depth polynomial explodes
(22-4,000x at half a page).

**G. Virtual pages: Rose's pre-registered prediction holds.** 6-bit PCHIP
hybrid of Qwen2.5-1.5B, every arm scored on the same 1,006 tokens and paired
against the archive at its integer pages (PPL 3.786); "match" is how many of 24
greedy tokens equal the baseline's continuation (results/v2_virtual_depth_qwen25-1.5b.json).

| arm | PPL | dNLL vs integer pages | top-1 vs baseline | match |
|---|---|---|---|---|
| all interior pages shifted +0.05 | 3.891 | +0.027 +/- 0.016 | 91.3% | 11/24 |
| shifted +0.10 | 4.231 | +0.111 +/- 0.025 | 83.3% | 5/24 |
| shifted +0.20 | 8.933 | +0.858 +/- 0.051 | 56.7% | 0/24 |
| shifted +0.33 | 1,241 | +5.79 +/- 0.14 | 7.4% | 0/24 |
| page inserted at x = 13.5, half strength | 3.889 | +0.027 +/- 0.007 | 94.8% | 12/24 |
| page inserted at x = 13.5, full strength | 4.145 | +0.090 +/- 0.017 | 87.3% | 10/24 |
| half-steps through layers 12-16, half strength | 4.168 | +0.096 +/- 0.018 | 86.8% | 7/24 |
| page appended at x = 27.5, linear, quarter strength | 164 | +3.77 +/- 0.11 | 20.8% | 0/24 |
| page appended at x = 27.5, linear, full strength | 5.6e7 | +16.51 +/- 0.16 | 0.0% | 0/24 |
| page prepended at x = -0.5, linear, full strength | 64.6 | +2.84 +/- 0.10 | 27.3% | 0/24 |

(1) **Extrapolation: confirmed, and it fails abruptly.** The gentlest arm, a
quarter-strength page half a step past the last layer, costs +3.8 nats; cubic
is no better than linear; prepending is as bad as appending. (2)
**Interpolation: partly confirmed.** A half-strength page inserted between two
layers costs +0.027 +/- 0.007, about three times the whole 6-bit quantization
loss, and its continuation matches the baseline for 12 tokens; shifting every
interior page by +0.05 leaves NLL unchanged within error but changes 9% of
top-1 predictions; +0.20 doubles perplexity and breaks generation. There is no
new layer hiding between two real ones: W(x) between orthogonal pages is a
mixture, and mixtures stop working after about a tenth of a page. (3) **Only
trajectory codecs: true by construction.** The first pass (128 tokens) reached
the same verdicts with noisier numbers.

**H. Engineering findings worth keeping.** (1) **Chebyshev depth fits were
numerically broken at real depths.** On uniform nodes the Vandermonde condition
number is 7.6e5 at 28 layers and the fitted coefficients are 2.5e4x the data
norm (2.7e10x at 64 layers); a float32 fit misreconstructed pages by 19% and
fp16 coefficients overflowed. Now: float64 chunked least squares, Chebyshev-
Lobatto nodes by default for `layer_chebyshev` (condition number about 1.5,
coefficient norm <= 0.47x data), and an encoder guard that raises on
ill-conditioning instead of writing a bad archive. (2) The identity-spline path
(K = L) made float32 copies of every layer of a group: 59 GB RSS on the 32B;
it now aliases the source tensors. (3) A generic bit unpacker produced ~9 GB of
temporaries per 1.5B pass; a word-based unpacker cuts 0.88 s to 0.18 s per 50M
elements. (4) Reading 38,770 tensor headers through per-key safetensors slices
took minutes; parsing the header JSON directly takes 0.2 s. And a property that
rebuilt a 38k-entry dict was being called per tensor inside loops. (5)
`set_weight_caching(True)` reset the memo on every call. (6) Virtual-page sweeps
re-decoded all K basis tensors per layer per x (natural-spline weights are
non-zero on every knot at fractional x); a decoded-basis cache plus a shared
`combine_basis` fixed it. (7) `compute_error_metrics` returned cosine > 1 on
50M-element tensors; reductions are float64 now. (8) Background logs piped
through `grep` without `--line-buffered` stay empty until exit. (9) Three concurrent jobs
at 16 + 12 + 20 OpenMP threads pushed the load average to 50 on 32 cores; the
thread budget across jobs has to be planned, not per job. (10) The GPU
synthesis parity unit test passes when run alone, but a full-model evaluation
on the GPU segfaults in the ROCm host-to-device path (exit 139, as before), so
every model number here is CPU.

**I. Corrections to the first README draft** (never published, but read):
"runtime bandwidth reduction 2.46x-3.56x" was wrong (weights are materialized
per layer; the win is storage and resident memory); "half as many floats per
page" was wrong (8 fp16 coefficients per 512 weights); "within 0.12 dB of the
theoretical Lloyd-Max optimum" compared against a measured centroid set, not
the textbook 20.22 dB; "hybrid stacks cross-layer compression" is false at
trajectory_ratio 1; max-error reductions were 2.5-4.5x, not 3.5-4.5x; and the
first GLM-5.3-Flash spacing scan was invalid (section F).

**J. What the larger models dictate for the next round.** (1) Stop tuning the
page curve: at 6 bits it is within 0.6 dB of the scalar-quantization optimum on
every tensor, and a +0.45 dB tensor gain produced no model-level change. (2)
At 4 bits the larger model separates the second-version codecs from the
first (3.3-3.6 sigma at 32B, nothing measurable at 1.5B) in a way tensor SNR
does not predict; worth one targeted experiment before moving on (compare the
16-level codebooks themselves, and layer-wise NLL under each codec). The lever
with real headroom beyond that is error compensation (choosing each weight's
coordinate against the layer's input covariance, GPTQ-style, with calibration
activations). It leaves the archive format untouched (b-bit coordinates plus a
curve) and changes only the encoder. (3) Sensitivity-aware bit allocation (a few layers at
6-8 bits, the rest at 4) is the other cheap lever the format already supports.
(4) Depth compression and arc-length spacing are closed. (5) Virtual pages are
closed as a capability; if anything in that direction is worth one more
afternoon "for science", it is skipping or duplicating a single real page, not
moving pages. (6) The honest framing for sharing: this is a 2.56x (6-bit) or
3.76x (4-bit) constant-factor format with a continuous depth curve attached, at
round-to-nearest quality, CPU-validated.

**K. State of the tree.** `waeq` 0.3.0; 109 CPU tests pass; new in this session:
`waeq verify SOURCE ARCHIVE` (locates every page of an archive on x against a
checkpoint and exits non-zero on a page that is not where it should be; the 1.5B
6-bit archive passes with all 196 pages within 0.0003 and cosine >= 0.9993);
nothing committed
or pushed. `scripts/export_standalone.py` assembles a clean copy (this package
plus the TinyStories pilot session) in a fresh directory without touching git; the GitHub repo is Rose's
call.

## Session 25 — 2026-12-02 — published; GPTQ-style compensation; GGUF in and out; the RoPE row layout

**A. What was registered before what.** No prediction was pre-registered for
compensation. The direction was Rose's ("GPTQ-style error compensation for 4-bit
is an acceptable next step"), and it follows from Session 24's conclusion that the
page equation sits at the scalar-quantization ceiling, so 4-bit gains had to come
from somewhere other than a better curve. The expectation carried in from the
GPTQ paper was: a modest gain at 4 bits, a larger one at 3 bits, none to find at
6. The first held, the second did not (section C). The GGUF work was asked for
as an experiment ("could an IQ4_NL model be turned into a WAEQ? or a WAEQ
materializing IQ4_NL weights?"), with no prediction attached. Everything below
is Qwen2.5-1.5B-Instruct on CPU in fp32 over the same 1,006 tokens as before.

**B. What was built.** `waeq/compensate.py`. Forward pre-hooks on every
`nn.Linear` accumulate H = sum(x x^T) over calibration tokens in fp32. For each
matrix, GPTQ (`gptq_indices`): dead input channels are zeroed, columns are
quantized left to right (or by decreasing diag(H) with `gptq_act_order`), the
error of each column scaled by the Cholesky factor of H^-1 is subtracted from
the columns still to come, with the lazy block update (blocksize 128) and 1%
damping of the reference implementation. The levels themselves are the page
codec's own curves (`PageQuantizer` fits exactly what `spline_quantile` or
`quantile_curve` would store, fp16 knots included, so its reconstruction levels
are the decoder's). The chosen indices are handed to the page codec through
`encode_tensor(..., indices=)` and `encode_trajectory(..., sub_kwargs=)`, so the
archive layout, the bytes on disk and the decoder are unchanged: nearest and
compensated archives of the same config have the same payload size and differ
only in `packed_idx`. Nearest-rounding payloads were checked byte-identical to
0.3.0 on eight configs after the refactor. A second mode, `imatrix`, fits each
page's codebook with per-input-channel importance (diag H): weighted Lloyd-Max
started from two points (the unweighted codebook, which a Lloyd step under the
weighted objective can only improve on, and importance^(1/3) mid-quantiles,
which move whole levels), keeping the better per page. Calibration is 32 whole
blocks of 1,024 tokens from WikiText-103 validation (seed 0), disjoint from the
evaluation passages; the per-layer H is cached on disk, reused by every archive
of the model, and deleted after use.

**C. Compensation results (paired against the source; `results/v2_compensation_qwen25-1.5b.json`).**

| Bits | Nearest dNLL | GPTQ dNLL | GPTQ − nearest (paired) | PPL ratio | Logit cos / top-1 |
|---|---:|---:|---:|---|---|
| 3 | +0.703 ± 0.049 | +0.678 ± 0.045 | −0.026 ± 0.041 | 2.02x → 1.97x | 0.800 / 59% → 0.825 / 65% |
| 4 | +0.206 ± 0.028 | +0.139 ± 0.019 | −0.067 ± 0.027 (2.5σ) | 1.23x → 1.15x | 0.925 / 81% → 0.948 / 83% |
| 5 | +0.061 ± 0.015 | +0.031 ± 0.009 | −0.030 ± 0.015 (2.0σ) | 1.06x → 1.03x | 0.979 / 88% → 0.986 / 90% |

- **GPTQ at 5 bits is indistinguishable from nearest rounding at 6 bits on this
  set**: paired +0.020 ± 0.012 (under two standard errors), at 5.25 against 6.25
  bits per parameter (981 against 1165 MiB). Since 6-bit is the quality target,
  this is the useful outcome of the session: 16% smaller for no measured loss.
- **At 4 bits about a third of the excess error goes** (0.206 → 0.139 nats). It
  does not reach 5-bit nearest (+0.079 ± 0.021 behind).
- **At 3 bits the paper's expectation failed**: no NLL change (−0.026 ± 0.041),
  although logit cosine and top-1 agreement both move (0.800 → 0.825, 59% →
  65%). At this size the model is already twice its source perplexity; better
  agreement per token does not become better likelihood.
- **Nulls.** Activation order: +0.027 ± 0.021 *behind* plain GPTQ. Importance-
  weighted codebooks (`imatrix`): −0.026 ± 0.022, under two standard errors.
  GPTQ on the Chebyshev curve against GPTQ on PCHIP: +0.012 ± 0.020, no
  difference. None is the default.
- **Cost.** 450-540 s to encode the 1.5B against 47-112 s for nearest rounding
  (the Python column loop: one iteration per input channel), plus about five
  minutes once for the calibration passes.

**D. The layer-level objective does not rank variants the way the model does.**
GPTQ optimizes tr(dW H dW^T) per layer on calibration text. It cuts that to
0.22-0.28x of nearest rounding at 3, 4 and 5 bits alike (5.6-6.6 dB), yet the NLL
gain goes from nothing (3 bits) to half the excess (5 bits). And activation order
has the best layer objective of all (0.218x) with a worse NLL than plain GPTQ.
So the surrogate is useful for proving the implementation does what it says (it
drops, monotonically in what it measures) and useless for choosing between
variants; only the end-to-end paired NLL can do that. An untested combination
(GPTQ on importance-weighted codebooks) was left untested for this reason.

**E. GGUF in and out (asked for by Rose; `results/v2_gguf_interop.json`).** A
from-scratch reader and writer for llama.cpp's format, with no dependency on
llama.cpp. Reader: mmap, all KV value types, dequantizers for F32/F16/BF16,
Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, IQ4_NL, IQ4_XS and Q2_K-Q6_K; IQ1/IQ2/IQ3 and
MXFP4/NVFP4 are recognized and refused by name. Writer: F32/F16/BF16, Q8_0,
Q4_0, Q4_1, IQ4_NL, single file. Against `llama-quantize` on a synthetic
checkpoint: dequant SNR agrees on all 12 quantized types, and our Q8_0, Q4_0 and
Q4_1 bytes are 100% identical to the C++ quantizer's (IQ4_NL 99.98%, same SNR).
`waeq encode model.gguf out.waeq` imports a quantized GGUF as a source (layers
0-1 of a Qwen2.5-1.5B Q8_0 file: 7 trajectory groups, 6.251 bits/param, cosine
0.9997). `waeq export-gguf` writes a GGUF from an archive with `--like` for the
metadata; the 6-bit PCHIP archive exported to Q8_0 and IQ4_NL runs in
llama.cpp with PPL 4.8185 and 5.1586 against 4.6681 for the reference Q8_0 of
the HF model.

**F. The RoPE row layout, caught in review.** The first version copied Q and K
rows as they are. That is right for NEOX-style models (Qwen, GLM-4, Gemma,
Phi-3, DeepSeek: the layout HuggingFace uses is the layout llama.cpp uses) and
wrong for Llama and Mistral: llama.cpp rotates adjacent channel pairs where
HuggingFace rotates the two halves of each head, and their GGUF files store the
query and key rows permuted. Measured on SmolLM2-360M-Instruct's official Q8_0
GGUF (llama architecture, 15 heads / 5 key-value heads): Q and K match the HF
weights at −2.9 dB as stored and at 42-45 dB after un-permuting the rows, with
V and O unchanged at 43-45 dB as controls. The fix is one swap
(`permute_qk_rows`: reshape each head into (2, d/2), swap the two axes, in one
direction on import and the other on export), verified both ways: an F16 round
trip on the test checkpoint is exact, and a Q8_0 export of the HF model is
byte-identical to the official GGUF for 288 of 290 tensors (two F32 norm
weights differ in their last bits, 151 and 177 dB), with the same
`llama-perplexity` (9.9495 ± 0.443).

**G. What GGUF can and cannot do for the "lightweight weights for ROCm" goal.**
The two directions Rose asked about are both possible and both lossy. A WAEQ
exported to IQ4_NL is a second quantization of an already 6-bit-quantized model
(PPL x1.105, against x1.032 for the Q8_0 export of the same archive): it buys
llama.cpp's GPU kernels, not quality per byte. A WAEQ made from an IQ4_NL GGUF
inherits that GGUF's error and adds its own. Where the exchange is useful: a
6-bit archive exported to Q8_0 loses almost nothing and runs anywhere llama.cpp
runs. The sizes are the hard part for GLM-5.3-Flash (321B): IQ4_NL is about
181 GB, a 4-bit WAEQ 159 GiB, and neither is resident in 124 GB of unified
memory, so the lever for that model is expert streaming (keeping attention,
shared experts and the KV cache on the GPU and paging routed experts), which is
a llama.cpp runtime property, not a format property.

**H. Threading (Rose's idea: "configurable threading for future pages, so
there's always a tensor working").** Built as `workers=N` on the encoder and
the runtime. Pages are fitted in chunks on a pool of N threads, each pinned
to one torch thread while the pool is open (and restored after), and with N
> 1 a background thread preloads the next layer group. `workers=1` is the
original code path, untouched. Two byte-equality traps were found on the
way: `pack_bits` pads to byte boundaries per call, so chunk boundaries have
to be aligned to whole bytes; and the whole-tensor monotonicity check that
chooses searchsorted or brute-force assignment has to be re-derived per
chunk on degenerate constant curves. With those fixed, every archive is
byte-identical to the sequential one (3 configs of the 1.5B at 12 workers
reproduce the published payload SHA-256; tests cover chunked-against-whole
equality across codecs, bits, shapes and chunk sizes). Measured on the merged
code with the machine otherwise quiet:

| Config | Workers | Wall | Peak RSS |
|---|---:|---:|---:|
| 6-bit PCHIP | 1 (32 torch threads) | 71.9 s | 11.1 GiB |
| 6-bit PCHIP | 32 | 63.6 s | 3.5 GiB |
| 4-bit block-DCT | 1 (32 torch threads) | 46.4 s | 11.1 GiB |
| 4-bit block-DCT | 32 | 37.5 s | 3.5 GiB |

The reading, which is less than the idea hoped for: the page fit was already
using every core through torch's intra-op threading, so the pool is worth
1.1-1.2x at a full core count and parity at 12-16 workers (a run under heavy
co-tenant load was even slower with 4 and 12 workers than without the pool).
What it does buy is 3.5x less peak memory, because a chunk's intermediates
replace the whole tensor's, and a group that keeps encoding while the next
one loads. A compensated archive ignores the pool (its Python column loop
wants all of torch's threads); the tests pin that the worker count cannot
change one.

**I. State of the tree.** `waeq` 0.4.0; 214 CPU tests pass; CI on Python 3.11
and 3.12 is green. Public: https://github.com/auRose94/waeq (MIT), with five
archives on Hugging Face (`auRose94/Qwen2.5-1.5B-Instruct-waeq-{pchip-6bit,
dct-5bit,dct-4bit}`, `auRose94/Qwen2.5-32B-waeq-{pchip-6bit,dct-4bit}`),
each verified by size and SHA-256 after upload; those archives are
nearest-rounded 0.3.0 encodes, and the compensated ones are not uploaded.
With Rose's approval the four 32B archives and the two GLM-5.3-Flash subset
archives were deleted after the uploads verified (96 GB); their measurements
stay in `results/`. New this session: `compensate.py`, `gguf.py`,
`gguf_writer.py`, `sources.py`, `--compensate`, `--workers`, `gguf-info`,
`export-gguf`, `generate --dtype bf16`. One correction to the record: the
first GGUF merge copied Q and K rows unchanged, which is wrong for
split-half-RoPE architectures; CI's first red run was a test importing across
test modules. Both were fixed before anything after them was pushed.

## Session 26 — 2026-12-02 — mixed precision: one bit width per matrix, and the proxy that had to be earned

**A. What was registered before what.** The direction was Rose's ("I'd still
like to continue with the next experiment; mixed precision"). The working
assumption carried in was that a matrix's calibration output error, the
quantity GPTQ minimises, ranks matrices the way it ranks rounding schemes. No
prediction was written down for how much a plan would gain. Two expectations
did not survive contact: that the output-error plan would beat uniform at
equal size (it did not, at three budgets), and that the gradient-weighted proxy
dropped earlier in the session was the worse of the two (its plan is the only
one at exactly 4.25 bits/param that beat uniform). The third expectation, that
the gain would be large, was also wrong, and section E gives the reason. All
numbers are Qwen2.5-1.5B-Instruct on CPU in fp32 over the same 1,006 tokens as
before (`results/v2_mixed_precision_qwen25-1.5b.json`).

**B. What was built.** `waeq/bitplan.py`: the per-matrix output-error profile
(`measure_sensitivities`, from the Hessians of `compensate.py`, no backward
pass; 196 matrices at four widths in about five minutes with cached Hessians),
a budgeted allocator (`plan_bit_widths`: a Lagrangian threshold and two
climbs, each improved by pairwise exchanges; within 2% of brute force on random
convex toys and 5% on non-convex ones), the first/last-layer heuristic
(`edge_layer_plan`), and JSON in and out. The encoder takes
`bit_plan={name: bits}` and passes a per-tensor config down the trajectory
path (`sub_configs`), so a layer group can carry mixed widths; the manifest
records the allocation. The container did not change: WAEQ0001 already stored
`bits` per basis, which is why a mixed archive loads with the 0.3.0 decoder.
CLI: `waeq plan-bits` (profile and plan, or `--first-layers/--last-layers`
for the heuristic) and `waeq encode --bit-plan`.
`benchmarks/probe_bit_sensitivity.py`: rounds a matrix or a group, on the fp32
source or on top of a fully quantized model, and reports the paired NLL
change. The allocator's near-optimality test caught two real bugs before any
benchmark ran: the exchange gain had the demotion's harm sign-flipped, so
every swap and its mirror looked like gains and the search ping-ponged
forever, and the demotion climb could return a plan over budget.

**C. The output-error proxy predicts the uniform curve and no plan.** The
profile summed over the model, relative to 4 bits: 3.62 / 1 / 0.26 / 0.06 for
3-6 bits. Measured uniform excess NLL, same order: 3.42 / 1 / 0.29 / 0.05.
That is a 10% proxy. The plans it builds under a byte budget are not:

| Plan (nearest rounding) | b/p | dNLL vs source | vs uniform at that size (paired) |
|---|---:|---:|---|
| widths 3-6, budget 4.25 | 4.25 | +0.214 ± 0.027 | +0.008 ± 0.027 vs 4-bit |
| widths 3-6, budget 5.25 | 5.25 | +0.094 ± 0.017 | +0.034 ± 0.019 vs 5-bit (1.7σ) |
| widths 2-5, budget 3.25 | 3.22 | +1.586 ± 0.065 | **+0.882 ± 0.059 vs 3-bit** (PPL ×4.88 against ×2.02) |
| the same 4.25 plan with GPTQ | 4.25 | +0.190 ± 0.022 | +0.050 ± 0.021 vs GPTQ 4-bit |

The proxy promised 0.49x, 0.46x and 0.48x the error of the uniform encoding at
the same size. Splitting the 4.25 plan in two located the error in both
halves: the 53 demoted matrices alone (everything else 4 bits) cost +0.102 ±
0.024 against a predicted +0.018, and the 69 upgraded matrices alone delivered
-0.075 ± 0.020 against a predicted -0.123. The halves add up (+0.027
implied for the whole by the two measurements, +0.008 ± 0.027 measured),
so this is a ranking error, not an interaction between the halves.

**D. Why: two things the per-layer error cannot see, and one it sees badly.**
Probes on the fp32
model, WikiText-103 validation (4,088 tokens, disjoint from the evaluation
passages), each row rounding one group of matrices and nothing else. NLL cost
of one unit of proxy error, layers 6-23, at 3 and at 4 bits:

| Projection | 3 bits | 4 bits |
|---|---:|---:|
| `o_proj` | 2.0e-4 | 4.2e-4 |
| `v_proj` | 2.1e-4 | 1.6e-4 |
| `down_proj` | 1.3e-4 | 1.2e-4 |
| `k_proj` | 1.2e-4 | (noise) |
| `up_proj` | 3.5e-5 | 2.1e-5 |
| `q_proj` | 2.4e-5 | 2.7e-5 |
| `gate_proj` | 1.7e-5 | 1.5e-5 |

- **Units.** The proxy is measured in each matrix's own output units. For
  `o_proj` and `down_proj` that output is the residual stream; for `v_proj` it
  is one linear map away. For `gate`, `up`, `q`, `k` the error is a
  pre-activation that must pass through the gating nonlinearity, the softmax
  and the block's output projection before it reaches anything the loss sees,
  and it arrives 4-15x weaker. The proxy holds 69% of the 4-bit error in
  `gate`/`up` and so buys bits for them with `down_proj` and `o_proj`. Every
  failing plan has the same shape: the 5.25 plan puts 16 `down_proj` at 3 bits
  while 83 of the 84 `q`/`k`/`v` sit at 5-6; the 3.25 plan puts 22 `o_proj` and 22
  `down_proj` at 2 bits.
- **Depth.** For `down`, `gate`, `up` and `o`, a unit costs 2-7x less in
  layers 1-5 and 24-27 than in the middle (e.g. `down_proj` 4.2e-5 against
  1.3e-4 at 3 bits; `gate_proj` 3.7e-6 against 1.7e-5). The proxy's top two
  matrices, layer 1 `gate_proj` and `up_proj` (7.7% and 5.9% of its total),
  cost -0.0004 ± 0.0019 and +0.0024 ± 0.0020 nats when rounded alone to 3
  bits. The 4.25 plan gave both of them 6 bits.
- **Context, a smaller effect than expected.** With everything at 4 bits,
  the cost of the 4.25 plan's demotions is estimated at 0.057 nats on
  WikiText from the in-context marginals and 0.044 from the clean-model
  probes, against +0.102 measured on the evaluation text (1.9x more
  sensitive than WikiText at 4 bits). So the raw proxy's 6x error on those
  demotions is units and depth; context adds about a third. What the clean
  model cannot price at all is an upgrade (5 and 6 bits), whose benefit per
  matrix is at the noise floor there; section E measures it in context.

The gradient-weighted proxy from earlier in the session (diagonal output
Fisher, dropped because the gradient at a converged model is tiny and uneven
across depth) happens to avoid the worst of the units error: its plan keeps
`k`/`v` at 6 and `o` at 5 almost everywhere and takes its bits from
`gate`/`up`/`down` in layers 10-20. It measured -0.063 ± 0.026 against uniform 4-bit, -0.065 ± 0.023
against the context-calibrated plan below and -0.071 ± 0.024 against the raw
plan. That it works is a measurement; why it works is not understood, and
with GPTQ on top it gains nothing (+0.001 ± 0.019 against GPTQ alone).

**E. Measuring in context makes the model predictive, not the plans good.**
With the whole model at 4 bits (uniform excess on this text: +0.108 ± 0.010;
3 bits +0.538, 5 bits +0.039, 6 bits +0.011), each (projection, layer band)
group was moved to 3, 5 and 6 bits: 84 forward passes, about 35 minutes.
Revaluing the profile with those marginals (a demotion slope and an upgrade
slope per group) predicts every plan that had already been measured:

| | predicted | measured |
|---|---:|---:|
| demotions only / upgrades only (rel. to uniform 4) | 1.51 / 0.58 | 1.49 / 0.63 |
| raw 4.25 plan / raw 5.25 plan | 1.09 / 0.31 | 1.04 / 0.46 |
| gradient-weighted 4.25 / 5.25 | 0.69 / 0.19 | 0.69 / 0.19 |
| first/last-layer heuristic (4.49 b/p) | 0.72 | 0.66 |

The plan that minimises this model promised 0.51x uniform 4-bit and measured
+0.003 ± 0.024; at 5.25 it promised 0.39x and measured -0.002 ± 0.016. The
marginals carry ±0.002-0.004 each and a planner selects the moves whose noise
points its way, so the optimum of the model is worth less than any plan the
model did not build. Pooling the marginals per projection (14 slopes instead
of 56) recovers -0.034 ± 0.028, not a difference. The ceiling is low for a
structural reason: the error falls about 4x per bit, so a budget-neutral swap
gives up 3-4 units on the demoted matrix for one on the upgraded one, and in
context every group's demotion to 3 costs 2-4x what its upgrade to 5 gains.
At the 3-bit budget, where the raw proxy's plan is catastrophic, the
context-calibrated plan (widths 2-5) is -0.094 ± 0.039 against uniform 3-bit
(+0.609 against +0.703; perplexity ×1.84 against ×2.02), with 18 residual
writers and 14 `gate`/`up`/`q` at 2 bits.

**F. What works at 4-bit size.** Adding bits beats moving them. The first and
last two decoder layers at 6 bits, everything else at 4 (4.49 b/p, 6% larger,
a 45 s encode): **-0.070 ± 0.018** against uniform 4-bit, -0.003 ± 0.020
against GPTQ (747 s). Choosing the raised matrices by the proxy's own ranking
(69 matrices at 5-6 bits, 4.53 b/p) did no better: -0.075 ± 0.020. For
Rose's target of 6-bit quality at 5-bit size, mixed precision adds nothing
reliable: at 5.25 the best plans are -0.021 ± 0.015 (gradient-weighted) and
-0.002 ± 0.016 (calibrated) against uniform 5-bit, and GPTQ at 5 bits is
-0.030 ± 0.015.

**G. The 3-bit question, with numbers.** On this 1.5B, uniform 3-bit is
+0.703 ± 0.049 nats (perplexity ×2.02); GPTQ does nothing (Session 25); taking
bits from the residual stream to fund it is catastrophic; the best plan found
is -0.094 ± 0.039. The error of the page codec keeps falling 4x per bit down
to 1 bit (E2/E3 = 3.9, 3.8, 4.4 on three matrices), so the codec is not what
runs out at 3 bits; the model is. In the AWQ paper's tables, plain INT3-g128
rounding takes OPT-1.3B from perplexity 14.6 to 119.0 and LLaMA-7B from 5.68
to 7.01, GPTQ on LLaMA-7B is worse than rounding (8.81), and keeping 1% of
weights in FP16 takes OPT-6.7B from 23.5 to 11.4 against 10.9 for FP16. Our
1.5B at ×2.02 sits where a 1-7B model sits for scalar post-training
quantization, and the 3-bit class for this codec will be decided by model
size and by outliers, not by the curve.

**H. State of the tree.** 226 CPU tests pass; CI on Python 3.11 and 3.12 is
green. New: `bitplan.py`, `benchmarks/probe_bit_sensitivity.py`, `plan-bits`,
`encode --bit-plan`. The GPTQ 5-bit archive of the 1.5B is on Hugging Face
since Session 25 I was written
(`auRose94/Qwen2.5-1.5B-Instruct-waeq-gptq-pchip-5bit`, tag `v0.4.0`). No
mixed-precision archive is published: the one that beats uniform is 6% larger
than the 4-bit archive and no better than the GPTQ archive already there.
Corrections to the session's own record: the first allocator (before the
tests caught it) could loop forever and return over-budget plans; the
"expected loss increase" of the first `plan-bits` output was the proxy's
value in its own units and never a prediction of nats; and the Hessian cache
path used by the early runs is on a USB drive that re-enumerated mid-session
(`/dev/sdb` became `/dev/sde`, nothing lost), which is noted here only so
that a reader of the bench logs does not take the I/O errors for a result.


## Session 27 — 2026-12-03 — three bits at 9B and 32B, the loader that zero-filled a model, and where the runtime's time goes

**A. What was registered before what.** The direction was Rose's ("We
should do the 3-bit work you stated"): the two open offers of Session 26
G, a WAEQ 3-bit encode and evaluation of Qwen3.5-9B and a llama.cpp
experts-at-IQ3/IQ4 test on GLM-4.5-Air, plus her question whether a Rust
runtime, an analytical compiler and a real test suite would be worth it.
The expectation carried in from Session 26 G was that model size is one
of the two things that will decide the 3-bit class. It was not written as
a number before the 9B ran. The three experiments added after the 9B
result (the first/last-layer plan at the 3-bit budget, Qwen2.5-32B at 3
bits, and the embedding exception) and the GLM-4.5-Air run had produced
no number when this paragraph was written, so their predictions are
registered here, at 00:38, before any of them exists:

| Pending experiment | Prediction |
|---|---|
| Qwen2.5-32B, uniform 3-bit | excess NLL between +0.45 and +0.70, perplexity ratio x1.6-2.0: size does not bring it near the x1.2-1.3 of published 3-bit results |
| Qwen3.5-9B, first/last 2 layers at 5 bits, rest 3 (3.50 b/p) | a real but small gain against uniform 3-bit, -0.05 to -0.15 nats, that does not restore generation |
| Qwen2.5-1.5B, matrices at 3 / 4 bits, embedding and lm_head at 8 bits | the embedding and output head carry between 15% and 35% of the excess NLL at each width; the matrices carry the rest |
| GLM-4.5-Air, experts at IQ3_S against IQ4_XS | +0.05 to +0.15 nats on WikiText, fluent output |
| GLM-4.5-Air, experts at IQ2_XS against IQ4_XS | +0.3 to +0.8 nats, visibly degraded output |

**B. The loader zero-filled a model, and nothing objected.** The first
3-bit run of Qwen3.5-9B scored perplexity 248,319.5 and a logit cosine of
0.0000. That number is ln(248,320) = 12.42 nats per token, the uniform
distribution over a 248,320-word vocabulary: the model had no weights.
The encoder had done its job; the archive held all 442 tensors. The
loader had not. Qwen3.5 text checkpoints name their tensors
`model.language_model.layers.N...`; the module tree of transformers 5.15
says `model.layers.N...`, and transformers bridges the two with a
renaming it registers per architecture (`PrefixChange(prefix_to_remove=
"language_model")`). `from_waeq` looked names up raw, hit
`if not store.has_tensor(name): continue` for all 249 linears and the
embedding, and `_materialize_remaining_meta_tensors` then replaced the
177 remaining meta parameters with zeros. Every step was quiet; the
benchmark printed "BENCH EXIT 0"; and an 8-bit control launched on the
same code produced the identical table row, which is what made it
certain that the number was the runtime and not the codec.

The fix is two changes in `runtime.py`. `stored_name_map` runs every
stored name through transformers' own conversion mapping
(`get_model_conversion_mapping`, or the `{pattern: replacement}` class
attribute of 4.x) and gives the store a model-name -> stored-name table,
applied before tied-weight aliases. And the gaps are refused: a Linear
or Embedding weight, a norm or a bias without a stored tensor raises
`ValueError` naming the first missing tensors and the first stored
names, instead of being zero-filled. `tests/test_runtime_names.py` encodes
a tiny Qwen3.5 text model saved under `model.language_model.` and
requires logit cosine above 0.999 (0.99994 measured; with the mapping
disabled the same test fails on the new error), and checks that an
archive missing a `down_proj`, or missing one layer-norm weight, is
refused. With the renaming in place all 274 matrices and 427 parameters
of the 9B are covered; the 15 stored tensors the model does not use are
the multi-token-prediction head. A coverage audit of the 30 local archives
(1.5B and 9B, no synthesis) finds no stored-gap in any of them, so no
published archive was ever affected: the bug needed a checkpoint whose
names differ from the module tree.

The lesson is the one the session's own docstring already states for
planners: a silent default is a wrong answer waiting for a benchmark.
Zero-filling was defensible when the runtime saw one architecture whose
names always matched; it became a trap the moment a second naming
convention arrived, and it took a near-lossless control to see it.

**C. Three bits on the hybrid 9B (Qwen3.5-9B; 1,040 tokens; source perplexity 2.910).**

| config | bits/param | smaller than fp16 | PPL | vs source | dNLL | logit cos | top-1 agree |
|---|---|---|---|---|---|---|---|
| 8-bit control | 8.25 | 1.94x | 2.913 | 1.001x | +0.001 ± 0.001 | 0.9998 | 99.2% |
| 4 bits | 4.25 | 3.76x | 3.154 | 1.084x | +0.080 ± 0.020 | 0.9564 | 82.8% |
| 3 bits | 3.25 | 4.92x | 5.561 | 1.911x | +0.647 ± 0.042 | 0.8475 | 66.4% |
| first and last 2 of 32 layers at 5 bits | 3.48 | 4.59x | 4.685 | 1.610x | +0.476 ± 0.038 | 0.8723 | 69.9% |

The first 3-bit and 8-bit runs of this model were of the zero-filled model that B describes
(perplexity 248,319, the natural log of the vocabulary). Every number here is from the rerun after
the loader fix; the bad records stay beside the good ones in the bench directory as
results_before_loader_fix.json and are not exported.

Three bits cost this model 8.1 times what four bits cost (+0.647 against +0.080), where the 1.5B
costs 3.4 times (+0.703 against +0.206) and the 32B 2.9 times (+0.194 against +0.066). Its greedy
continuation at 3 bits is ten line feeds and nothing else. Against uniform nearest rounding the
ratios are 2.02 (1.5B), 1.91 (9B) and 1.21 (32B): size rescues the dense family and does not
rescue this hybrid.

The registration said the first and last two layers at 5 bits (3.48 bits/param) would recover
−0.05 to −0.15 and would not restore generation. It recovered −0.171 ± 0.022 against uniform
3-bit, a quarter of the excess, and generation came back coherent (it lists two questions about
cubic splines where the source lists one). Both halves of the prediction were wrong in the
pessimistic direction. The plan is still +0.396 ± 0.035 behind 4 bits, which is 0.77 bits/param
larger.

The page codec is not where the 3-bit loss comes from: at 3 bits it rebuilds a page at 13.8 to
14.4 dB against 10.5 to 11.1 dB for uniform per-128 rounding at the same width (the Gaussian bound
is 14.62 dB), and the model collapses all the same. What the codec has no slot for is a salient-
weight exception inside a matrix. The AWQ paper's table is the same story in another codebase: RTN
at INT3-g128 costs OPT-1.3B a factor of 8.1 in perplexity and OPT-6.7B a factor of 2.2, and
keeping 1% of the 6.7B's weights in FP16 brings that to 1.05.

What makes the 9B the odd one out is not the 3-bit number by itself (OPT-13B at ×4.5 in that table
is worse) but that its 4-bit cost is already as small as the 32B's. The candidates are its 24
linear-attention layers and its untied 248k-vocabulary embedding and head; the runs that would
tell them apart were still in the queue when this was written (H).

One of those runs finished before the commit. With the embedding and the head both at 6 bits
(mixk_pchip_3e6; 3.91 bits/param, because the untied 248k-vocabulary tables are a large share of
this model) the 3-bit archive measures +0.563 ± 0.041, perplexity ×1.76, and its greedy
continuation is still only line feeds. The paired comparison against uniform 3-bit was not
exported yet at this point; unpaired the difference is −0.085. Spending 0.66 bits/param on the
embedding and head does not do what 0.23 on four edge layers did, so the tables are not where this
model's 3-bit damage sits, and the 24 linear-attention layers are the candidate left.

**D. Three bits at 32B (Qwen2.5-32B; 1,006 tokens; source perplexity 2.985).**

| config | bits/param | smaller than fp16 | archive | PPL | vs source | dNLL | logit cos | top-1 agree |
|---|---|---|---|---|---|---|---|---|
| 3 bits | 3.25 | 4.92x | 12.4 GiB | 3.625 | 1.214x | +0.194 ± 0.027 | 0.9044 | 72.5% |
| first and last 2 of 64 layers at 5 bits | 3.37 | 4.75x | 12.9 GiB | 3.516 | 1.178x | +0.164 ± 0.023 | 0.9198 | 72.4% |
| first and last 4 of 64 layers at 5 bits | 3.49 | 4.59x | 13.3 GiB | 3.471 | 1.163x | +0.151 ± 0.022 | 0.9232 | 73.1% |
| 4 bits (Session 26) | 4.25 | 3.76x | 16.2 GiB | 3.190 | 1.069x | +0.066 ± 0.015 | 0.9741 | 83.5% |

The registration said +0.45 to +0.70, a perplexity ratio of 1.6 to 2.0, by extrapolating from the
1.5B's ×2.02. Measured: +0.194 ± 0.027, ×1.21, with a greedy continuation that reads like the
source's. Wrong by more than two standard errors at its nearest edge. The 32B is usable at 3.25
bits/param, 4.92x smaller than fp16.

The first and last two of its 64 layers at 5 bits (3.37 bits/param) recover −0.030 ± 0.012, 15% of
the excess for 0.12 bits/param. A quarter of a bit on the edge layers buys more at 3 bits than the
same quarter bit bought at 4 on the 1.5B; at 32B it moves a model that already works, where at 9B
it is what brings generation back.

The first and last four layers (eight of 64, 3.49 bits/param) recover −0.043 ± 0.014 in total, so
the second quarter bit, spent on six more layers, bought −0.013 ± 0.005: less than half of the
first. The cheap part of the 3-bit excess sits in the edge layers and is small; the remaining
0.151 nats will not come out two layers at a time.

**E. The embedding and the output head are a separate problem (1.5B).** The
encoder page-codes the token embedding and the lm_head at the width of
everything else, and `keep_embeddings_fp16` aside there was no
measurement of what that costs. In the 1.5B the tied embedding is 233M
of 1.54B parameters, 15% of the model. A plan that raises only it
(`planner="embed"` in the benchmark; the tied lm_head is the same
tensor), matrices left alone, same 1,006 tokens:

| Matrices | Embedding and head | b/p | dNLL vs source | vs uniform (paired) | PPL ratio | Top-1 |
|---|---:|---:|---:|---:|---:|---:|
| 3 | 3 | 3.25 | +0.703 ± 0.049 | | ×2.02 | 59% |
| 3 | 6 | 3.70 | +0.516 ± 0.046 | **-0.187 ± 0.020** | ×1.68 | 72% |
| 3 | 8 | 4.01 | +0.519 ± 0.046 | -0.185 ± 0.020 | ×1.68 | 71% |
| 4 | 4 | 4.25 | +0.206 ± 0.028 | | ×1.23 | 81% |
| 4 | 6 | 4.55 | +0.167 ± 0.026 | **-0.039 ± 0.010** | ×1.18 | 85% |
| 4 | 8 | 4.86 | +0.168 ± 0.026 | -0.038 ± 0.009 | ×1.18 | 85% |

Registered prediction: the embedding and head carry 15-35% of the
excess at each width. Measured: 27% at 3 bits (0.187 of 0.703) and 19%
at 4 (0.039 of 0.206), so it holds. What was not predicted is the
shape: the gain is complete at 6 bits. Going from 3 to 6 bits on 15% of
the parameters removes a quarter of the 3-bit loss, and going on to 8
removes nothing more (-0.002 at both widths, inside the standard error).
That is a threshold, not a slope: at 3 bits the embedding and the head
are broken in a way that costs a fixed 0.19 nats, and above 6 bits they
contribute nothing measurable. The 1.5B's greedy output is fluent at
every width in the table, so on this model the effect is in the
distribution, not in coherence. It does not make a smaller archive:
4-bit matrices with an 8-bit embedding (4.86 b/p) are +0.107 ± 0.023
behind uniform 5-bit (5.25 b/p), and at 4-bit size the first/last-layer
plan buys twice as much per byte. The 1.5B ties the embedding to the
lm_head, so which of the two carries the loss cannot be seen here; the
9B (untied) would split them; that run was still in the queue when this was written (section H).

**F. llama.cpp's 3-bit class on GLM-4.5-Air: in flight.** The question is what low-bit experts
cost in a runtime built for them. The pipeline measures the F16 copy on the eval tokens, IQ4_XS
throughout (4.25 bits/weight nominal), the experts at IQ3_S, and the experts at IQ2_XS; in both
low-bit variants the expert down projections stay IQ4_NL because their rows of 1408 are not a
multiple of 256, which every IQ type below IQ4_NL needs. One importance matrix from 16 batches of
2,048 tokens of the calibration text; perplexity over 4 chunks of 2,048 tokens; 28 threads, CPU
only, started once the waeq benches release the cores. The pipeline script, its logs and the
analysis script that writes results/v2_glm45-air_experts_llamacpp.json live in a scratch directory
outside the repository (kept across reboots, aged out after 30 days). The results follow in an addendum.

**G. Where the runtime's time goes (the Rust question).** Measured on
Qwen2.5-1.5B-Instruct in fp32 on this CPU. With the weights memoized,
the plain transformers model generates 4.52 tokens/s and the waeq model
4.42: the Python layer around the matmul costs 2%, so a port of the
runtime has nothing to give back on that path. Without the memo every
token re-synthesizes the model, 197 matrices and 1.54 billion weights:
5.2 s per token against 0.23 s of matmul, a factor of 23. That is the
path a native synthesizer would attack. Per matrix it is 24 ms on
average, 3.1 ns per weight, with the 13.8M-weight MLP matrices at 31-48
ms and the tied 233M-weight embedding at 440 ms.

The bit unpacker was the largest piece of it: 49 ms of an 80 ms decode of
one 13.8M-weight matrix when timed alone. The general path of
`unpack_bits` (widths 3, 5, 6 and 7) now reads each field with eight
column-wise shifts instead of one shift per weight, and is 12.4 ms for
the same stream; the output is bit-identical, checked against a
bit-by-bit reference on random byte streams at seventeen lengths
(`test_unpack_bits_matches_a_bit_by_bit_reference`) and by the
byte-identity tests the thread pool already had. The matrix is now 36
ms, of which the unpacker is 12-17 ms, the integer conversions 1-4 ms
and the rest is the curve evaluation and the gather. At about 60 MB of
traffic per matrix (10 MB packed in, 55 MB of fp32 out) a native
implementation should reach 4-6 ms, so the honest expectation for a
native synthesizer is 6-8x on the uncached path, not a multiple of the
cached one.

What none of this changes is the arithmetic of the cached path: a
materialized fp32 1.5B model moves 6 GB of weights per token. The only
way to go faster than a materialized model is to never materialize it,
which means a kernel that decodes pages inside the matrix product. At
6.25 bits/param that kernel would read 2.56x fewer weight bytes per
token than fp16; whether the machine is bandwidth-bound enough to return
that is a property of the device, not of the language the kernel is
written in.

**H. State of the tree when this was committed.** Measured and exported: the 9B control, 4-bit,
3-bit, 2x5 and embedding-and-head-at-6-bits records (results/v2_full_model_qwen35-9b.json); the
32B 3-bit, 2x5 and 4x5 records (v2_full_model_qwen25-32b.json); the 1.5B 8-bit control and the
four embedding plans (v2_full_model_qwen25-1.5b.json, v2_mixed_precision_qwen25-1.5b.json).

In the queue on the machine, each waiting on the one before it: the 9B with the embedding alone
and the head alone (mixk_pchip_3e6i, 3e6o), 4 bits with both at 6 (mixk_pchip_4e6), the edge grid
(mixe_pchip_3_2x6, 3_4x5, 3_8x4), and its small tensors at 8 bits (mixn_pchip_3e8: 24 conv1d
kernels and 48 in_proj halves; mixn_pchip_3e8w: those plus 9 k_proj and 9 v_proj); then the GLM
pipeline of F. Their records go into an addendum to this session. A watcher deletes the 9B follow-
up archives and its 8-bit control archive once their bench finishes, so that the 58 GB IQ4_XS file
fits beside the 221 GB F16 copy on the scratch disk; the F16 copy is to go when the pipeline is
done with it.

The static explainer is published as the Space auRose94/waeq
(https://huggingface.co/spaces/auRose94/waeq). A Gradio Space that generates from the archive is
written and waits on a PRO subscription, which Hugging Face requires for Gradio and Docker Spaces.

**Addendum, 02:31: the nine follow-up runs on the 9B.** They were in the queue when H was written; mixk_pchip_3e6 had finished by the commit and its paired error is −0.085 ± 0.012 against uniform 3-bit. Same 1,040 tokens. The paired column is against uniform 3-bit unless named.

| config | bits/param | PPL | vs source | dNLL | paired | top-1 | greedy output |
|---|---|---|---|---|---|---|---|
| 3 bits, uniform | 3.25 | 5.561 | 1.911x | +0.647 ± 0.042 | | 66.4% | line feeds only |
| 72 tensors under 1M parameters at 8 bits (mixn_pchip_3e8) | 3.25 | 4.112 | 1.413x | +0.346 ± 0.031 | −0.302 ± 0.025 | 75.8% | fluent |
| the same plus 18 k_proj and v_proj under 8.4M (mixn_pchip_3e8w) | 3.30 | 3.957 | 1.359x | +0.307 ± 0.031 | −0.340 ± 0.026 | 75.3% | fluent |
| embedding alone at 6 bits (mixk_pchip_3e6i) | 3.58 | 5.394 | 1.853x | +0.617 ± 0.041 | −0.030 ± 0.008 | 68.1% | line feeds only |
| head alone at 6 bits (mixk_pchip_3e6o) | 3.58 | 5.268 | 1.810x | +0.593 ± 0.042 | −0.054 ± 0.009 | 67.7% | line feeds only |
| embedding and head at 6 bits (mixk_pchip_3e6) | 3.91 | 5.109 | 1.755x | +0.563 ± 0.041 | −0.085 ± 0.012 | 68.4% | line feeds only |
| first and last 2 layers at 6 bits (mixe_pchip_3_2x6) | 3.60 | 4.605 | 1.582x | +0.459 ± 0.038 | −0.189 ± 0.023 | 71.5% | a loop of "1. 1. 1." |
| first and last 8 layers at 4 bits (mixe_pchip_3_8x4) | 3.65 | 4.109 | 1.412x | +0.345 ± 0.032 | −0.303 ± 0.026 | 73.0% | fluent |
| first and last 4 layers at 5 bits (mixe_pchip_3_4x5) | 3.67 | 4.385 | 1.507x | +0.410 ± 0.034 | −0.238 ± 0.022 | 70.9% | fluent |
| 4 bits with embedding and head at 6 bits (mixk_pchip_4e6) | 4.69 | 3.173 | 1.090x | +0.086 ± 0.020 | +0.006 ± 0.005 against 4 bits | 82.9% | fluent |

Where the 3-bit damage sits is located. The 72 smallest matrices of the model, the 24 conv1d kernels and the 48 in_proj halves of its linear-attention layers, are 0.1% of the archive at 8 bits, and keeping them there recovers −0.302 ± 0.025, 47% of the excess, at 3.25 bits/param; greedy output is fluent again. That is what 0.40 bits/param on the first and last eight layers buys (−0.303 ± 0.026), for nothing. The 18 k_proj and v_proj under 8.4M parameters add −0.039 ± 0.008 for 0.04 bits/param. +0.346 is still a damaged model, with 4 bits at +0.080: about half of this model's 3-bit excess is in tensors that cost nothing to keep, and the rest is spread.

The edge grid at the 3-bit budget, against uniform 3-bit: two layers at 6 bits (3.60 bits/param) −0.189 ± 0.023, eight layers at 4 bits (3.65) −0.303 ± 0.026, four layers at 5 bits (3.67) −0.238 ± 0.022; against the two-layers-at-5 plan of section C (−0.171) the increments are −0.017 ± 0.009, −0.131 ± 0.020 and −0.066 ± 0.012. At this size wider beats deeper: for the same bytes, 4 bits across eight layers recovers more than 5 bits across four. Perplexity and coherence do not rank the plans alike: the two-layers-at-6 plan measures no better than the two-layers-at-5 one and its greedy output is a loop, where the 5-bit plan's is coherent.

The embedding and the head: both at 6 bits −0.085 ± 0.012 for 0.66 bits/param; the head alone −0.054 ± 0.009, the embedding alone −0.030 ± 0.008, the head against the embedding −0.024 ± 0.012. On the 1.5B (E) the same exception bought 27% of the excess for 0.12 bits/param; here it buys 13% for 0.66, because the untied 248k-vocabulary tables are most of this model. At 4 bits it measures nothing (+0.006 ± 0.005), as on the 1.5B.

None of these was registered: the small-tensor plan and the split of the embedding from the head were added after A was written, on the 9B's 3-bit result, and are reported as found. The combination the numbers point at, the 72 small tensors at 8 bits together with the first and last eight layers at 4 bits (about 3.65 bits/param), has not been run. The 9B follow-up archives and its 8-bit control were deleted after this bench to make room for the GLM outputs; each re-encodes in 3 to 5 minutes.

**Addendum, 07:00: section F, the GLM-4.5-Air run.** The local ROCm build of llama.cpp, CPU only, 28 threads. One importance matrix from 16 batches of 2,048 WikiText-103 validation tokens (rows 0-1500); perplexity over 4 chunks of 2,048 tokens (rows 2000-3760), 8,192 tokens. Paired by chunk mean, 3 degrees of freedom.

| variant | bits/param | PPL (llama.cpp's +/-) | against F16 | against IQ4_XS |
|---|---|---|---|---|
| F16 | 16 | 4.0865 (0.132) | | |
| IQ4_XS throughout | 4.38 | 4.2706 (0.140) | +0.044 ± 0.020 (x1.045) | |
| experts IQ3_S, down IQ4_NL, rest IQ4_XS | 3.88 | 4.7063 (0.160) | +0.141 ± 0.048 (x1.152) | +0.097 ± 0.049 (x1.102) |
| experts IQ2_XS, down IQ4_NL, rest IQ4_XS | 3.22 | 5.3379 (0.187) | +0.267 ± 0.059 (x1.306) | +0.223 ± 0.050 (x1.250) |

The registered predictions (A): IQ3_S experts against IQ4_XS "+0.05 to +0.15 nats, fluent output" measured +0.097 ± 0.049, inside the range; fluent output was not tested, no generation was run. IQ2_XS "+0.3 to +0.8" measured +0.223 ± 0.050, under the range: the registration was too pessimistic, by about 1.5 standard errors at its lower edge.

What the log allows. llama-perplexity prints the running perplexity after each chunk and a final estimate; there are no per-token values in the log, so the chunk means were recovered from the running values and paired. The +/- it prints is 3.2% to 3.5% relative for every variant. The source is not on this machine and the construction of that error was not checked; it fits a token-level standard error and not a four-chunk one, which would be 0.13 in log space for the F16. Combined unpaired for a difference it gives 0.046 to 0.049, and by it everything but IQ4_XS against F16 is more than two standard errors; paired by chunk, IQ4_XS against F16 is 2.2.

Two things about the tool. The first IQ2_XS quantization stopped on blk.46, the multi-token-prediction block: the forward pass never runs it ("model has unused tensor ... ignoring"), so the importance matrix holds nothing for it, and IQ2_XS, which requires the matrix for every tensor, refuses. The second attempt kept that block at IQ4_NL, but the rule came after the expert rule on the command line, and llama-quantize applies the first --tensor-type rule that matches a tensor, so the block's two expert tensors were still IQ2_XS. The third put the block rule first and ran. The IQ3_S file has that block quantized without a matrix, which that type allows; the block is unused at run time, so it touches no measurement.

Time: the importance matrix 2 h 45 min on the 221 GB F16 copy, read through mmap once per batch; the F16 perplexity 39 min; each quantization 4 to 15 min; the perplexity of a quantized file 2 min. The F16 copy was deleted after the run, its first and last 200 MB compared with the original on Warehouse 1 first.

For scale: an importance-matrix runtime costs x1.31 on this 110B MoE at 3.22 bits/param and x1.15 at 3.88, where waeq's uniform 3-bit costs x1.21 on the dense 32B at 3.25 and x1.91 on the hybrid 9B. waeq has no whole-model number for GLM-4.5-Air, so this is the reference a 3-bit class for waeq has to match, not a comparison with it.

## Session 28 — 2026-12-03 — a 40B mixture-of-experts model runs from an archive: stacked experts, their threads, and what the interpreter lock allows

**A. What was asked, and what was registered.** The direction was Rose's: "a collection of models that people actually want to use for people to try this archive system with", with Flint-1.1 named, and after the restart "I'd like to adjust the stacked-expert loading to be multi-headed, so there's concurrency. We can work on Flint now!" No number was registered for Flint's 4-bit or 6-bit cost before the run, and none for the thread scaling: both are reported below as found. What was carried in from Session 27 was the observation that under this encoder a model of 9B or more costs +0.07 to +0.08 nats at 4 bits and measures as its source at 6; Flint is the first mixture-of-experts model and the first model whose tokenizer makes fewer than a thousand tokens of the eight passages.

**B. The gap the model exposed.** transformers builds Flint with 732 parameters. The 36,734 per-expert tensors of its checkpoint become, per MoE layer, `mlp.experts.gate_up_proj` of shape [256, 1024, 2048] and `mlp.experts.down_proj` of shape [256, 2048, 512], the layout Qwen3-MoE uses as well. The archive stores what the checkpoint has, one tensor per expert, each a member of a cross-layer trajectory (`model.layers.*.mlp.experts.0.gate_proj.weight`, 47 members). The strict loader of Session 27 maps names one to one and refuses what it cannot find, so an archive of Flint did not load. transformers declares the assembly itself, as a `WeightConverter` in its conversion mapping: source patterns with a `*` for the expert index, one target pattern, and the operations `MergeModulelist(dim=0)` followed by `Concatenate(dim=1)` for gate and up, `MergeModulelist(dim=0)` for down.

**C. What was built.** `src/waeq/merged_params.py`, pure functions. `read_declaration` accepts a converter only of that shape and leaves any other alone (a parameter it would have filled stays on the meta device, where the loader refuses it); `merge_declarations` collects them for a model; `plan_merges` lists, for every model parameter a declaration fills, the stored names of its pieces in expert order and names the first one the archive lacks; `assemble` allocates the parameter once and fills it piece by piece, so a layer never holds two copies of itself. The loader calls it before the remaining meta parameters are filled. One thing learned on the way: a parameter on the meta device cannot take a new tensor through `.data`, it is replaced on its owning module. The tests save a tiny Qwen3-MoE the way its checkpoints are saved, one tensor per expert: logit cosine above 0.999 against the source; every expert slot matches its own tensor and is orthogonal to its neighbours; a checkpoint that lacks one expert is refused by name; a checkpoint whose text tensors sit under `model.language_model.`, the shape a multimodal wrapper stores, is renamed and assembled. 254 tests collected, 253 passing on transformers 5.15 and on 5.25.1 (the GPU parity test of section F is deselected on this machine).

**D. Flint-1.1 at 4 and 6 bits.** Flint-1.1 (RecursiveSI, Apache-2.0) has 49 layers of hidden size 2048; 47 of them route each token to 6 of 256 experts of intermediate size 512 beside a shared expert, and the first two are dense. That puts 37.85B of its 39.79B parameters, 95%, in 36,096 expert tensors. The run: transformers 5.25.1 (the `flint` architecture is not in the installed 5.15), bf16 on CPU, the payload streamed from disk, 30 threads, the same eight passages (978 tokens under this tokenizer), nearest rounding (`results/v2_full_model_flint-1.1.json`). Source: NLL 2.2793, perplexity 9.7694.

| config | Archive (GiB) | vs BF16 | bits/param | PPL | PPL ratio | dNLL vs source | Logit cosine | Top-1 agreement |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v2_hybrid_pchip_4b` | 19.71 | 3.76x | 4.25 | 10.4914 | 1.074x | +0.071 +/- 0.061 | 0.9968 | 70.7% |
| `v2_hybrid_pchip_6b` | 28.98 | 2.56x | 6.25 | 9.7832 | 1.001x | +0.001 +/- 0.031 | 0.9990 | 85.1% |

Paired: 6-bit against 4-bit -0.070 +/- 0.062 (1.1 sigma).

- **Six bits measures as the source here as well**: +0.001 +/- 0.031, perplexity x1.001, logit cosine 0.9990, at 29.0 GiB against 74.1 GiB for the BF16 checkpoint. Nothing in the codec knows that these matrices are experts: they are pages in cross-layer trajectories like every other matrix.
- **Four bits costs +0.071 +/- 0.061, the order of the dense 9B (+0.080 +/- 0.020) and 32B (+0.066 +/- 0.015), and is measured three to four times less precisely.** The passages are 978 tokens under this tokenizer, and the per-token differences spread more on this model. Its logit cosine is the highest of the three at 4 bits (0.9968 against 0.9564 and 0.9741) and its top-1 agreement the lowest (70.7% against 82.8% and 83.5%): the two rank agreement differently, and on this many tokens neither is a verdict on output quality. The paired 6-bit-against-4-bit difference (-0.070 +/- 0.062) is the same statement seen from the other side.
- **The greedy continuations are coherent text that thinks out loud.** Of the prompt "Explain in two concise sentences why cubic splines avoid Runge oscillations compared to high-degree polynomials:", given bare, without Flint's chat template, the source continues 'they are local, piecewise polynomials of degree 3, alternated with knots, alternated with slopes, alternated supporters. The user wants a step stare,'; the 6-bit archive opens with the source's first eight words and goes on 'loc... (cut. The user wants a two-sentence explanation. Avoid the least-squares... irrelevant. Keep it concise'; the 4-bit archive starts elsewhere: '(1) they satisfy the smooth fit condition (2) they satisfy the edge behavior condition.\n\nWe need answer. Need parse. User asks: "Explain in two conci'. None of the three has answered the question after 48 tokens.
- **Time.** Encoding 20 minutes for the 4-bit archive and 31 for the 6-bit. Generation ran at 6.5 tokens/s for the 6-bit archive on an otherwise idle machine; the 4-bit record's own figure (1.4 tokens/s) was timed while the thread measurements of section E held about half the cores, and says nothing about the model. The quality figures are deterministic and unaffected. That contamination is recorded in the results file, and it should not have happened: a benchmark and a measurement that compete for the same cores were run at the same time.

**E. Concurrency for the expert stage: a thread pool that was slower than one thread, and the processes that are not.** The request was concurrency in the stacked-expert load. The first version was a thread pool. The reader's file access was made positional (`os.pread`, so that threads share one open archive; the old seek-then-read misread 6 to 11 of 768 reads under forced thread switches, and a locked fallback covers Windows, which has no `pread`), a second entry point decodes a piece on the calling thread so that an outer pool spreads pieces without each spawning its own inner pool, the statistics counters sit behind a lock, and the assembly kept a bounded number of pieces in flight and copied each into its slot as it landed. It was correct: one checksum across every worker count, bitwise against the sequential fill. It also measured well on layers 10 and 11 of the real archive, 3.3-3.5x at four threads, and that number was wrong in the way a measurement is wrong when it compares two things under conditions it did not set. Flint's own encode held about 16 cores throughout, and the base it compared against, the default path, was torch's sixteen intra-op threads fighting thirty of another job's. Three controlled measurements on the same 1,536 pieces took the story apart:

| configuration | wall | per piece | process CPU time |
|---|---:|---:|---:|
| whole 4-bit archive, idle machine, `OMP_NUM_THREADS=30`: 1 worker, then 4 threads | 203.5 s, 186.2 s | 5.6 ms, 5.1 ms | |
| one worker, sixteen intra-op threads, machine busy | 40.4-41.3 s | 26.3-26.9 ms | |
| one worker, one torch thread, machine busy | 6.3-11.3 s | 4.1-7.4 ms | 1.0 core |
| four threads, one torch thread each | 12.4-12.5 s | 8.1 ms | 2.1-2.2 cores |
| eight threads | 14.0-14.1 s | 9.1 ms | 2.2 cores |
| sixteen threads | 14.5-14.7 s | 9.5 ms | 2.2 cores |
| four processes | 3.0-4.2 s | 2.0-2.7 ms | |
| eight processes | 2.9-3.3 s | 1.9-2.1 ms | |
| sixteen processes | 2.6-2.9 s | 1.7-1.9 ms | |

- **On an idle machine the threads bought 1.1x** (the whole-model load), because the default path already used the cores: torch spreads each operation over its intra-op pool.
- **On a busy machine that pool is the problem.** Sixteen intra-op threads took 26 ms a piece where one thread takes 5.5, so the loader now pins this stage to one torch thread: the best single-process configuration in either condition (5.6 ms a piece idle, the same under load).
- **Against that fair base, the thread pool is a regression**: four threads take 1.5x longer than one and burn 2.2 cores doing it. The cause is the interpreter lock. A piece's decode is about seventy small tensor operations with Python between them, 14 `.to()` calls alone, and every operation hands the lock to a waiting thread. The evidence that separates the lock from the memory system, on 64 pieces of the fixture: the production decode took 0.138 s on one thread, 0.064 s on four and 0.082 s on sixteen (2.2x at best), while the same pieces' single `gather`, the one operation among them long enough to run without the lock, took 0.066 s on one thread, 0.023 s on four and 0.013 s on sixteen (5.1x). Batching pieces into bigger operations is not the way out: 1.25x sequential at k = 4 or 16, and with eight threads 0.8x at k = 4 and 0.02x at k = 64, when each thread allocates outputs of hundreds of megabytes.
- **Processes have no lock to hand around, and they are what the loader ships.** `src/waeq/piece_workers.py`: a pool of forked children created once per model, each inheriting the open archive and the piece function through the fork, pinned to one torch thread by an initializer, writing its range of experts into the parameter, which `assemble` puts in shared memory for the duration and copies into private memory at the end (`/dev/shm` is a 63 GB tmpfs here, less than Flint's 76 GB of experts, so a shared parameter cannot be kept). The digest of the built parameters is the same for every count and nothing stays shared; a test makes the parent forget the piece function after the fork, so that only the children can fill anything. About 2.4-4x on the two-layer job against one thread. A child's exception comes back raised in the parent (a missing piece or one that does not fit is refused exactly as in-process). A child that stops answering is a `WorkersStalled` after 60 s plus 100 ms a piece, after which the pool is terminated and the remaining parameters load in the parent. Linux only; elsewhere the stage always runs in the parent. Python warns when a multi-threaded process forks; the warning is filtered at the fork site with the reason next to it: the children run tensor operations and nothing of the parent's other threads, as PyTorch's own loader workers do, and the watchdog is the way out.

**F. The GPU parity test after the restart.** `test_cpu_gpu_synthesis_parity` died with a segmentation fault in 10 of 10 runs, in a clean `git worktree` of `440c851` as well as in the working tree, always at `bytes_to_tensor` (`src/waeq/codecs/base.py:86`), which is `numpy` to `torch.from_numpy` to `.to("cuda")`. It is not waeq: a bare process that imports only torch dies the same way on `torch.zeros(64).to("cuda")`, on `.pin_memory().to("cuda")` and on `torch.ones(1).to("cuda")`, survives `torch.zeros(64, device="cuda")`, and which variant dies changes from run to run (float32, float64, bool, one element and 4 MiB have each both passed 2,000 copies and crashed). The restart changed nothing relevant: the same kernel as the boot before, and no kernel, ROCm, mesa or python upgrade in `pacman.log` for 2026-12-02 or 2026-12-03. What raises the rate is CPU load: idle, the test is a coin flip; with a benchmark pinning about 15 of 32 cores it never passed. CI is CPU-only and never sees it. A note that had the test under the wrong name (`test_gguf_roundtrip_gpu_parity`) was corrected.

**G. Small things.** Archives now bundle `chat_template.jinja` with the tokenizer files, the way transformers 5 ships a chat template separately from `tokenizer_config.json`; it round-trips through an archive on both stacks (a unit test and a load check). The two Flint archives were encoded before that and do not have it; their cards say so. `benchmarks/bench_full_model.py --load-workers N` passes the worker count to the loader and prints the load time. A coverage check of Qwen3.8-27B, the next model in the collection, was first run with the checkpoint renamer in the wrong direction (it maps checkpoint key to model key and is applied to the stored names) and reported all 851 parameters missing; applied the right way round, on 5.15 and on 5.25.1, all 851 resolve, and the checkpoint's other 348 tensors are the vision tower (333) and the prediction head (15). The loader was right and the check was wrong, and nothing had tested renaming together with stacked experts, the exact shape of a multimodal MoE checkpoint; one of the tests of section C now does.
**H. The whole-model check.** The 4-bit archive loaded four times in separate processes on an otherwise idle machine, with a SHA-256 over every stacked parameter's raw bytes compared afterwards: 94 parameters, 37.85B values, identical in all four. In one process (one torch thread, the default) 203.5 s, of which the expert stage is 201.7 s and the rest 0.3 s, because the dense weights are synthesized when a layer first runs. With the four threads of the first version 186.2 s: 1.1x, which is what exposed section E. With 8 processes 47.8 s and with 16 processes 38.9 s, 4.3x and 5.2x, for a peak resident memory of 71.8 to 72.6 GiB in every case. The 94 parameters are 47 layers times gate_up and down; 37.85B of the model's 39.79B parameters, 95%, are in them.

**I. Qwen3.8-27B: the text model of a vision-language checkpoint.** Added to the collection at Rose's request. The checkpoint is 51.8 GiB of BF16 and 27.78B parameters in 1,199 tensors: the text model (26.9B), a 27-block vision tower (333 tensors, 0.46B) and a one-layer prediction head (15 tensors). transformers builds `Qwen3_5ForCausalLM` from the wrapper config, on 5.15 and on 5.25.1 alike, with 851 parameters that all resolve in the checkpoint once its renaming is applied; the archive stores everything and runs the text model. Same eight passages (1,040 tokens), bf16 on CPU, nearest rounding (`results/v2_full_model_qwen38-27b.json`). Source: NLL 0.9512, perplexity 2.589. No prediction was registered.

| config | Archive (GiB) | vs BF16 | bits/param | PPL | PPL ratio | dNLL vs source | Logit cosine | Top-1 agreement |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v2_hybrid_pchip_4b` | 13.78 | 3.76x | 4.25 | 2.6610 | 1.028x | +0.0275 +/- 0.0122 | 0.9737 | 88.1% |
| `v2_hybrid_pchip_6b` | 20.24 | 2.56x | 6.25 | 2.6179 | 1.011x | +0.0111 +/- 0.0047 | 0.9962 | 94.7% |

Paired: 6-bit against 4-bit −0.016 +/- 0.012 (1.4 sigma).

- **Four bits costs +0.0275 +/- 0.0122, less than anywhere else measured with this encoder** (the hybrid Qwen3.5-9B of the same family: +0.080 +/- 0.020; the dense 32B: +0.066 +/- 0.015), perplexity x1.028. Within this hybrid family the 4-bit cost falls with size: +0.080 at 9B, +0.027 at 27B. Whether 3 bits also becomes usable at this size was not measured.
- **Six bits costs +0.0111 +/- 0.0047, 2.3 sigma**: a small loss that this set resolves, perplexity x1.011, logit cosine 0.9962, top-1 agreement 94.7%. The 32B measured +0.005 +/- 0.004 and the 1.5B +0.010 +/- 0.008 at 6 bits.
- **The greedy continuations** of the source and of both archives give the same two-sentence answer ("Cubic splines avoid Runge oscillations because they are piecewise low-degree polynomials (degree 3) ..."), the 6-bit one nearly word for word.
- **Two stacks.** The benchmark ran on 5.15. Under 5.25.1 the archive loads and runs, and both it and the source move: on the first passage the source gives 2.881 against 2.883 and the 4-bit archive 2.789 against 2.785, single tokens up to 0.18 nats apart; under 5.15 the archive reproduces the benchmark's per-token NLL to the last digit. The two versions compute this architecture differently, source included, and the archive's excess is the same on both (+0.097 and +0.092 on that passage).
- **Time.** Encoding 757 s at 4 bits and 1,182 s at 6. The records' generation speeds (1.39 and 1.37 tokens/s) were timed while the measurements of section E shared the machine: the same mistake as in section D, made twice in one session, and again not a figure about the model.

**J. Published, and what is next (her word, 2026-12-03).** Her answer to the state above: "Please commit and upload everything to Github and HuggingFace. I'm very happy with the results and think making a rust version would be wise, so we can get closer to the metal and unlock more levers for optimization. Python is still at its core an interpreted language, and JIT and Cython go so far in speeding things up. And please tag this release." She also asked for one Hugging Face repo per model holding its waeq versions, "to cut down on entries on my profile and match how unsloth does their quant repos". Done on that word: this session's work is committed and tagged `v0.6.0`; the four archives are published in two repos, `auRose94/flint-v1.1-waeq` and `auRose94/Qwen3.8-27B-waeq`, each with a card and a `metrics.json` covering both widths (the earlier single-archive repos were left as they are). The Rust version is her decision for what comes next. What section E measured bears on its shape: the decode of a piece is about seventy small operations that an interpreter dispatches one at a time, a single core does a Flint expert piece in 5.5 ms, and real threads without an interpreter lock would remove the forked processes and their shared memory altogether. Not started: Qwen3.8-Flash-Next and the layer-at-a-time loading it needs. Inkling-2-Mini is not worth an archive (no source above 4 bits exists).

## Session 29 — 2026-12-03 — WoEQ: the decoder in Rust, bit for bit with the Python one, and the interpreter lock left behind

**A. What was asked, and what was registered.** Her word after Session 28: "I'm very happy with the results and think making a rust version would be wise, so we can get closer to the metal and unlock more levers for optimization. Python is still at it's core an interpreted language, and JIT and Cython go so far in speeding things up." She wanted a name other than `waeq`, which she reads as UK slang; WoEQ is her pun, "Weights over Equations, so it's woke", and she settled it when the decoder ran: "Commit, create the repo on GitHub, and keep the name." What Section 28.E had put forward as the reason for a port was an observation, not a prediction with a number: a piece's decode is about seventy small operations dispatched one at a time, and one core does a Flint expert piece in 5.5 ms. No number for the Rust decoder was registered before it was measured; every figure below is as found.

**B. What was built.** [WoEQ](https://github.com/auRose94/woeq): a library, a command line (`woeq inspect --verify`, `names`, `decode`, `bench`) and a Python module, `woeq_native`, that decodes into a caller's torch tensor without a copy and releases the interpreter while it runs. The container; the two page curves (`spline_quantile`'s PCHIP, `quantile_curve`'s Chebyshev); the three trajectory codecs; bit unpacking for one to eight bits; the casts; and the chunked page decode, a chunk of 4,096 pages per job on scoped threads that write disjoint slices of the output, each page's curve evaluated once into a table of levels and gathered from. It decodes what the published archives contain. It does not decode `dct_block` or the first-draft page codecs, and it has no encoder.

**C. Bit for bit, and what that took.** The Python decoder is torch and numpy operations, and torch does not always compute float32 as the textbook says: its CPU `linspace` runs a fused multiply-add (first half `(-1) + step * i`, second half `1 - step * (n - 1 - i)`, with `step` the float32 of 2/(n-1)), which keeps one rounding where two separate ones would give another last bit in the level coordinates; its cast to bfloat16 rounds to nearest even and writes `0xffff` for a NaN. Each was found by a primitive hashing differently from the torch op it mirrors, then reproduced. The result: every primitive, and a 56-tensor archive with a little of everything, hash the same in both languages in all four output dtypes on any thread count (the golden files are made by the Python package and committed; 32 Rust tests and 11 through torch, run on x86-64 and arm64 in CI); and samples of the three published archives, 582 tensors of Flint-1.1 4-bit, 376 of its 6-bit and 306 of Qwen3.8-27B 4-bit, 9.4 billion elements, zero mismatches. The one thing not bit-exact is a spline trajectory evaluated between knots: Python takes those weights from a float32 LAPACK solve, whose rounding depends on the BLAS, and WoEQ solves the tridiagonal system in float64; on a knot both give a unit vector exactly, which is where every layer of a stored model sits, and between knots they agree to 4e-6 in the weights.

**D. Speed.** The same tensors, warm page cache, Python pinned to one torch thread for a like-for-like per-core figure:

| Sample | Elements | Python, 1 thread | WoEQ, 1 thread | WoEQ, 16 threads |
|---|---:|---:|---:|---:|
| Flint-1.1 4-bit, 582 tensors | 0.71 G | 3.7 s | 0.48 s (7.7x) | 0.045 s |
| Qwen3.8-27B 4-bit, 306 tensors | 8.19 G | 33.1 s | 5.6 s (5.9x) | 1.00 s |
| Flint-1.1 4-bit, all 36,734 tensors | 39.79 G | | 25.8 s | 2.7 s |

- **6 to 8x per core, which is the interpreter's share.** 0.68 ns an element on one core is 2.7 GiB/s of bfloat16 written from 4-bit coordinates, where the Python decoder takes 4.0 to 5.3 ns for the same element on the same core. The arithmetic did not change, since it is the same bit for bit: what went away is the dispatch of seventy operations per piece through the interpreter, and a Rust thread needs no fork to get away from the lock. Sixteen threads reach 8 to 15 G elements/s, where the machine's memory bandwidth begins to matter more than the decoder.
- **Through the module, into one 74 GiB tensor it keeps: 4.0 s on 16 threads**, at 74.9 GiB of resident memory, against 38.9 s for the stage with 16 forked processes (2.7 s when each tensor is dropped after it is decoded, 25.8 s on one thread).
- **The lookup in vectors, and 3.7x more on a core.** With the interpreter gone, a page was one loop over its 512 coordinates, each a byte loaded, an entry loaded from the table and a store, one at a time on a CPU built to do 64 at once. For 4- and 6-bit coordinates into 16-bit elements the lookup now takes 64 at a time with AVX-512 (`src/lookup.rs`): `vpmultishiftqb` cuts the coordinates out of the packed bytes where they lie, and `vpermw` picks them from the table, held in two registers. It cannot change a bit, because a lookup only chooses among entries that were rounded before it ran; a test sets it against the loop on every count up to 200, and the golden files and the archive samples pass through it. The path is chosen at run time from the CPU's instructions, so one binary serves every x86-64 and arm64; it needs Rust 1.89, where the AVX-512 target features were stabilized. No number was registered for it either. One bug on the way, caught by that test: the table was loaded 16 entries wide for 6 bits as well, and coordinates 16 to 31 picked a zero.

| Sample | Elements | Python, 1 thread | WoEQ, 1 thread | WoEQ, 16 threads |
|---|---:|---:|---:|---:|
| Flint-1.1 4-bit, 582 tensors | 0.71 G | 3.7 s | 0.13 s (28x) | 0.031 s |
| Flint-1.1 6-bit, 376 tensors | 0.47 G | 7.0 s | 0.13 s (53x) | 0.026 s |
| Qwen3.8-27B 4-bit, 306 tensors | 8.19 G | 33.1 s | 1.5 s (22x) | 0.35 s |
| Flint-1.1 4-bit, all 36,734 tensors | 39.79 G | | 10.2 s | 0.56 s |
| Flint-1.1 6-bit, all 36,734 tensors | 39.79 G | | 13.8 s | 0.88 s |

- **22 to 53x on a core, past the interpreter's share.** 0.19 ns an element is 5.4 G elements a second, 10.7 GiB/s of bfloat16 written from 4-bit coordinates on one core.
- **On 16 threads the machine's memory is the limit, and no longer the decoder.** Qwen's sample goes through the module into the 15.3 GiB tensor it keeps in 0.39 s, 25 G elements/s, 50 GB/s of bfloat16 written; written a second time into the same tensor it takes 0.33 s, so a first write costs little more than any other (transparent huge pages are on here). The whole 74 GiB of Flint into one kept tensor was timed three times in one process, at 1.8 to 3.8 s by how the machine stood for memory, and is not reported as a figure; the loader's number in section E is, each of its runs in a fresh process. What is left of a page on one core is its curve: 27 float32 divisions for the slopes of an 8-knot page, then seven operations a level.

**E. The loader uses it.** `src/waeq/native.py`: for a stacked parameter, the plan of where each stored piece goes (the checks of `assemble`, on the stored shapes) is handed to the module with the pieces' byte offsets, and the module fills the parameter on its own threads. `from_waeq(..., decoder=...)`: `"auto"`, the default, takes the module when it is installed, the parameters are on the CPU in a float dtype, the pieces' slots are whole runs of the parameter, and the module reads every piece; `"native"` needs the module and says where to get it; `"python"` keeps the forked processes. The whole-model check of Section 28.H, repeated through the Rust module: the 94 stacked parameters of Flint's 4-bit archive, 37.85B values, **the same SHA-256 as all four Python loads**, and the load takes **4.1 s on 16 threads** (2.3 s in the expert stage, 0.3 s for the rest, the rest of the time transformers building the model), against 38.9 s with 16 processes and 203.5 s in one, at 72.6 GiB of resident memory. With the one-at-a-time lookup it had been 6.0 s, 4.1 s of them in the expert stage; the check was run again after the vectors, with the same 94 digests. The tests decode a small stacked archive both ways, in float32 and bfloat16, and compare bitwise; they cover the fallbacks. 259 pass with the module installed; without it 257 pass and 2 skip.

**F. What the machine taught on the way.** Three things cost time and are written down so that they do not again. torch 2.15 on Python 3.14 does not export the buffer protocol for its tensors (`memoryview(t)` fails), so the module reaches a tensor through `data_ptr()`, `numel()` and their like, and keeps the buffer path for numpy. DLPack's legacy capsule is named `dltensor`; torch renames it `used_dltensor` and runs the deleter itself, so a capsule destructor that does not check the name frees twice at exit. And two early benchmarks read 2.3 GiB/s because an upload held the disk: they were discarded and run again on an idle machine, the rule of Sections 28.D and 28.I applied to storage this time.

**G. What is next.** The lookup in vectors was the step approved on her word "The next steps seem like good ones", and it is in. Not started, in the order they would pay: the curve in vectors, which is most of a page's time on one core now, and worth less than the lookup was, since a load on many threads no longer waits on the decoder; float32 and float64 elements through the vector path, which gather one at a time today; the same lookup for arm64, which has a table instruction of its own in NEON. Queued by her for later: the encoder in Rust, and `dct` archives. Not started: Qwen3.8-Flash-Next and the layer-at-a-time loading it needs.

## Session 30 — 2026-12-03 — generation timed, the dense weights through the module, and the encoder in Rust, byte for byte

**A. What was asked.** Her word after Session 29: "Change HF model cards to the new version, mention the increased speed and let's try to redo the benchmarks to include token generation speed. We should totally add vpmultishiftqb support, if anything that makes the archives more portable. We should do the encoder port while we re-bench the models, as you queued." Read as four things: the cards on the new release, a re-benchmark that times generation, the vector lookup for the CPUs that have no AVX-512, and the encoder port she had queued. No number was registered for any of them.

**B. Generation speed.** `bench_full_model.py` times 64 greedy tokens after its evaluation passages (first token, median token, rate over the rest), and the new `bench_load.py` times a cold start in a process of its own: the load, the first token, which pays for the dense synthesis, and the rate over the tokens after thirty-two have gone by. Both published models again, bf16, weight caching, 16 load threads through WoEQ's module. Every quality figure is the published one to the last digit.

| | Load | First token, cold | 4 bits | 6 bits | BF16 source |
|---|---:|---:|---:|---:|---:|
| Flint-1.1, 39.8B | 5.1 s / 5.8 s | 1.8 s / 2.1 s | 5.4 to 5.8 tokens/s fresh; 7.19 in the benchmark | 5.8 fresh; 6.93 in the benchmark | 4.61 |
| Qwen3.8-27B | 0.8 s / 0.9 s | 5.0 s / 6.0 s | 1.45 fresh; 1.38 in the benchmark | 1.47 fresh; 1.39 in the benchmark | 1.42 |

- **Qwen's 1.4 tokens/s is the model.** Flint's first 4-bit record carried 1.4 tokens/s taken under another job's load, and Qwen's record reads the same. Re-measured in four runs, cold and after evaluation, at 4 and 6 bits, the source gives 1.42 and the archives 1.38 to 1.47: a 27B dense model in bf16 on this CPU makes 1.4 tokens a second, and the archive costs it nothing measurable.
- **The archive generates faster than its source on Flint**: 5.4 to 7.2 tokens/s against 4.61 for the BF16 checkpoint under transformers 5.25.1, which also takes 148 s to load where the archive takes 5. Why the source is the slower one is not established.
- **Flint's rate is set by how the threads are placed, and nine fresh runs do not reach the benchmark's.** Fresh processes give 5.36 to 5.83 tokens/s at 4 bits, one after another, for 4, 8, 16 or 32 load threads and 30 or 32 OpenMP threads alike. The benchmark's run gave 7.19 (a median token of 139 ms). What was ruled out, each by a run: the evaluation passages before it (5.59 before them and 5.60 after, one process); the page cache (6.5 GiB of files cached while the model is up, and the disk reads nothing during generation, because the experts are materialized by the load); the age of the process (flat over 250 tokens, 5.3 to 5.9 in every stretch). What was found: the fastest token takes 130 to 140 ms in every run, so the benchmark's run kept a pace every run touches, and a process pinned to one logical CPU a core (`taskset -c 0-15`) falls to 1.60 tokens/s, 627 ms a token. By a count of the parameters a token reads, about 4 GB of materialized weights a token, that is 22 GB/s at 5.5 tokens/s and 6 at 1.6. Generation wants every hardware thread it can have, and why a run keeps the best pace is not known.

**C. The dense weights go through the module.** After the load, the first forward synthesizes every dense weight, and that was the last large cost in Python: on Qwen3.8-27B the first token waited 89 s for it, on Flint 14 s. A dense weight is one entry decoded at a knot, so `runtime._native_weight` hands it to `woeq_native` as the loader hands the pieces of a stacked parameter, and the weights are the Python path's to the last bit (tests decode both ways, in float32 and bfloat16). Python keeps a tensor that is not on the CPU, is not one of the four float dtypes, would be extrapolated, or belongs to a trajectory read between two knots; below a million elements the pool costs more than it saves.

| Cold start, 16 threads | Load | First token | Load + first token, before | Peak RSS |
|---|---:|---:|---:|---:|
| Flint-1.1 4-bit | 4.9 s | 1.8 s | 19.7 s | 75.4 GiB |
| Flint-1.1 6-bit | 6.2 s | 2.1 s | 22.5 s | 75.4 GiB |
| Qwen3.8-27B 4-bit | 0.6 s | 5.0 s | 90.1 s | 51.6 GiB |
| Qwen3.8-27B 6-bit | 0.6 s | 6.0 s | 104.5 s | 51.6 GiB |

One bug on the way, caught by a test that was already there: the loader's accounting charged a whole trajectory group's bytes to each of its members, and `fp16_bytes_per_equation_byte` fell below its floor; it counts the member's own arrays now. The results are in `results/v2_speed_*.json`, with the runs before the change kept under `before_dense_synthesis`.

**D. The encoder in Rust, and the same bytes.** `woeq encode SOURCE OUTPUT --bits N` in WoEQ: what the published archives hold, which is the `hybrid` codec over `spline_quantile` pages with a spline trajectory, from a SafeTensors checkpoint in BF16, FP16, FP32 or FP64; knots, page size, Lloyd iterations and thread count as options, and `--embeddings-fp16` for the one switch the Python encoder has that is off by default. The pages of a tensor are fitted on scoped threads, each with its own scratch; the archive is written in place, its arrays in the order the manifest names them, the payload hashed as it goes and its SHA-256 patched into the manifest text; nothing larger than a tensor's fit is held, and the whole of Flint passes in 2.2 GiB.

- **It could be byte for byte, because the Python fit is plain float32 in a known order**: the centroids start from two order statistics, every bin is summed in the order of the page's elements, the knots are taken at the float32 points of a `linspace`, and the assignment is a search for the first midpoint not below a value. torch's `linspace` is a fused multiply-add (Section 29.C), and that was the one place the textbook and the library part.
- **Three checks.** Pages from `fit_spline_quantile_pages` at nine settings, ties, a constant page and an outlier among them: knots and coordinates equal. Qwen2.5-1.5B-Instruct at 6 bits: a payload of 1,206,209,696 bytes with the SHA-256 of the archive the Python encoder had written the day before. Flint-1.1 at 4 bits: the published archive's **21,137,420,096 bytes, SHA-256 `47e52620…` on both sides**, the hash the published manifest records; the manifests agree field for field and in order, except for `chat_template.jinja`, which the source directory holds now and Python's own bundling includes with the same bytes.
- **237 s for 39.79 billion parameters, where Python takes 20 minutes.** On 32 threads, at about 15 cores' use and 2.23 GiB of memory.
- **Three bugs on the way, each caught by a check and none by reading.** The patch point of the hash was searched for with `"sha256"::` (a colon in the format string and one more as an argument): a unit test. Embeddings were passed through as float16 unconditionally, where the Python encoder does so only when asked and its published archives fit them: the 1.5B archive came out 1.5 GB against 1.2. And the count of pages was handed to the fit as the length of one, so every page was 512 pages' worth of weights and came out a smooth bell: the knots of the first page were right when it was fitted alone and wrong in the archive, which took a trace to see. The generator of the golden files had never seeded torch's generator, so `unit.json` could not be written twice the same way; it is seeded, and two runs agree.
- **Not fast enough yet.** A Lloyd iteration is a binary search per element against sixty-three midpoints, ten times over, and that is most of the time. The page is sorted for its order statistics already; the boundaries of the bins could be searched once per iteration in the sorted page and the sums still taken in the page's own order, which keeps the bytes and should take most of the search out. Not done, not registered.

**E. The lookup on the CPUs that have no AVX-512.** Her word: "We should totally add vpmultishiftqb support, if anything that makes the archives more portable." Read as the lookup for every CPU the archives may be read on: the AVX-512 path ran on no Intel desktop of the 12th to 14th generations, on no Zen 2 or 3, on no Apple or Graviton core, and in no CI runner. `Lookup` names four paths and `for_page` chooses at run time: AVX-512 where the CPU has F, BW, VBMI and VBMI2; else AVX2, 32 coordinates at a time, where byte shuffles cut the fields out of the packed bytes and look them up in a table of sixteen entries a lane, four such tables for 64 levels and the bits above the fourth blending among them; else, on arm64, NEON, 16 at a time with its table lookup; else the loop. `WOEQ_LOOKUP` names a path to take instead, to time one on a CPU that has a quicker one.

| Sample, 1 thread | AVX-512 | AVX2 | the loop |
|---|---:|---:|---:|
| Flint-1.1 4-bit, 582 tensors | 0.11 s | 0.13 s | 0.46 s |
| Flint-1.1 6-bit, 376 tensors | 0.13 s | 0.16 s | 0.61 s |
| Qwen3.8-27B 4-bit, 306 tensors | 1.43 s | 1.56 s | 5.21 s |

- **AVX2 keeps 79 to 92% of AVX-512's throughput on this CPU and is 3.3 to 3.8 times the loop.** On 16 threads the two are the same, 0.38 and 0.39 s for the Qwen sample, where memory sets the pace.
- **Each path picks what the loop picks.** Every kernel is held to the loop for 4 and 6 bits at every length up to 200, in a buffer that ends where the stream does; and the three published-archive samples, 1,264 tensors, hash the same as the Python decoder's through AVX2 and through the loop: zero mismatches.
- **One bug in the AVX2 kernel, caught by that test on its first run:** all the low nibbles of a block were looked up before all the high ones, where a byte's low nibble is an even coordinate and its high nibble the odd one after it.
- **The NEON kernel was written without a compiler for it, and CI's arm64 runner was its first.** This machine has no arm64 target and no QEMU. The first compile there found five errors of the kind only that compiler sees: an intrinsic that returns a struct and not a pair of registers, two arguments wanting a reinterpret, a pointer step wanting its `unsafe` block. The first run failed as the AVX2 kernel had, every low nibble of a block before every high one. The second failed in a way no x86 kernel could have. Every coordinate from 32 up came back as the lower half's entry with the seventh bit of each byte taken from the upper half's, because NEON's select works a bit at a time where the AVX2 blend takes a whole byte from its sign bit, and the mask held that one bit. And the second half of every sixteen coordinates came out as entry zero, because the zip of the low halves already held all four groups and half of it was taken for all. Both were read off the test's own numbers: its table and its stream were rebuilt in Python from the test's seed, the kernel's outputs decoded to indices, and the extraction emulated against the stream before the third commit. It passes there now, with the golden files through it.
- **QEMU does not emulate the AVX-512 the kernel needs.** The most capable CPU QEMU 10.2 offers has AVX2 and none of F, BW, VBMI and VBMI2, so the AVX-512 kernel is held to the loop on the Ryzen above and nowhere else; the job there runs the AVX2 kernel a second time, under translation. And an edit of that job cut the Python module's job out of the workflow for two commits, which showed when a run listed three jobs where there had been four; it is back.
- **A zsh trap, written down so that it does not bite twice:** `path` is tied to `PATH`, so a loop variable of that name empties the command path.

**F. What is next.** Landed on her word ("Commit and push both", "0.8.0", "Upload after CI is green"): waeq 0.8.0 at `056a0c7`, tagged `v0.8.0`, CI green on 3.11 and 3.12; WoEQ through `9b03120`, CI green on x86-64, arm64, the Python module and under QEMU; and the two model cards on the Hub pinned to the release. Then: a waeq CI job that builds WoEQ and runs the suite with the module; and, on her word, the faster Lloyd loop of section D. Queued by her for later: `dct` archives. Not started: Qwen3.8-Flash-Next and the layer-at-a-time loading it needs.

## Session 31 — 2026-12-05 — false pages at the ends of a trajectory: what frees the end pages, and what a copy does

**A. What was asked.** Her word: "Could you make false tensor pages at -1 and L-1 to create knot data that would help pages 0 and L (length) have more accuracy next to it respectively? That way the curve has more reconstruction data to help make the weights accurate." Read as one false page beyond each end of a trajectory, at x = -1 and x = L, stored like its other keyframes. When the fitted false pages turned out to be large (section D) her next word was: "What if you made the false pages copies of the first and last pages, so the data can't conflict as easily?" No number was registered for either.

**B. Where it can act.** A trajectory below ratio 1.0: `layer_spline`, or `hybrid` with `--trajectory-ratio` under 1. At ratio 1.0, which every archive published so far uses, every page is its own keyframe and comes back as stored, and both options refuse it. So this is a finding about depth compression, which Session 24 measured at its floor (6 dB at K/L = 0.75), not about the shipped configuration.

**C. What holds the end pages back.** A natural cubic spline is straight at its outer knots: its second derivative is zero at page 0 and page L-1. Trained weights do not end that way, and the least-squares fit pays for it in the pages nearest each end. A fitted false page one step beyond each end takes the straightness instead, and on the real pages the fit becomes the least-squares spline with free end conditions. Qwen2.5-1.5B-Instruct, 28 layers, K/L = 0.75, three roles averaged (`down_proj`, `o_proj`, `q_proj`, leading 1024x1024 block), SNR in dB of the whole stack and of the five pages from one end inward; the other end is the same (`results/v2_ends_qwen25-1.5b.json`, `benchmarks/bench_ghost_knots.py`):

| `layer_spline` | bits/param | whole stack | page 0 | page 1 | page 2 | page 3 | page 4 | middle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| as shipped, 21 keyframes | 12.00 | 6.15 | 17.6 | 6.5 | 3.5 | 5.7 | 8.9 | 6.03 |
| false pages, 23 keyframes | 13.14 | 7.72 | 101.5 | 57.6 | 35.4 | 20.3 | 10.5 | 6.06 |
| as shipped, 23 keyframes (equal storage) | 13.14 | 7.58 | 22.3 | 10.2 | 5.3 | 4.6 | 6.9 | 8.56 |
| white control: shipped / false pages | 12.00 / 13.14 | 6.02 / 7.48 | 17.1 / 101.4 | 6.5 / 57.4 | 3.5 / 35.2 | 5.8 / 20.1 | 8.9 / 10.4 | 6.02 / 6.05 |

- **The end pages were not the worst pages, but they were held far below what the data allows**: 17.6 dB as shipped against 6.0 in the middle, and 101.5 dB once the end is free. The four pages next to each end gain too (6.5 to 57.6, 3.5 to 35.4, 5.7 to 20.3, 8.9 to 10.5), and from the fifth page in they are as they were.
- **It is the spline and not the weights.** A control of unrelated Gaussian pages reproduces every page of the real profile within 0.3 dB. The per-page SNR is the leverage of that page in the least-squares fit, -10 log10(1 - P_ii), which does not depend on the data; the real pages sit a little above it because the weights have a little in common across depth (on `o_proj` a common mean holds 3.6% of the energy, and centred neighbours have cosine -0.02 to -0.05).
- **How far it reaches depends on the knot gap.** At K/L = 0.5 the end page goes from 9.6 to 30.0 dB and page 1 from 1.9 to 12.5, page 2 gains 0.8; at K/L = 0.25 the end page goes from 4.2 to 10.8 dB and page 1 gains 0.7.

**D. What the false pages are.** They are not layers and not predictions of one. The spline bends its end by pushing on them, so they are levers: on the 1.5B they are 16 to 20 times a real page in norm at K/L = 0.75, 5 to 8 at 0.5 and 2 to 4 at 0.25, with cosine 0.25 with the end page at 0.75 and 0.6 at 0.5 (`o_proj`). Three properties, each now a unit test:

- **Where they sit changes nothing on the real pages.** Every C^2 cubic spline on the real knots extends to a natural spline on wider ones, so the fit on the samples is the same for any position and any number of false knots; only their own values move. A page step beyond the end is the closest a knot gap can be, and the closer they sit the smaller they come out: 16x and 20x a page at a page step against 25x and 32x at a knot gap, with the basis at condition 21 against 32. They sit at x = -1 and x = L, as she asked.
- **They grow fast as the knot gap closes on the page step**, and the fit stops being usable. At 28 pages a false page is 18x at K/L = 0.75, 57x at 0.86, 127x at 0.89 and 588x at 0.93, where the false knots bring the count of knots up to the count of pages and the fit is an interpolation; at 64 pages that case is 217,000x and the float32 fit is off by 0.39 from the float64 one. The condition number of the basis depends on the knot gap alone (133 at K/L = 0.89 at 28 and at 64 pages), so the encoder guards on it: `GHOST_KNOT_MAX_COND` is 100, the gap of 1.14 pages, K/L up to about 0.87. Past it the false pages cost more than they give: through the 4-bit page codec at K/L = 0.89 (levers 132x) page 1 comes back at 7.8 dB against 15.6 as shipped, where at 0.85 (60x) it is 11.6 against 11.4 and the pages beyond it still gain. At 6 bits every accepted configuration gains.
- **Two false keyframes are the price**, 4% of the archive at 64 layers and 9% at 28. A second false knot on a side adds nothing and is refused.

**E. Copies: her follow-up, measured.** Her thought was that a copy cannot conflict with the data. Measured on `o_proj` of the 1.5B at K/L = 0.75 in float64 with a one-off script (the benchmark holds the two arms it led to), SNR of pages 0 to 3:

| beyond each end | keyframes | page 0 | page 1 | page 2 | page 3 | whole stack |
|---|---:|---:|---:|---:|---:|---:|
| nothing (as shipped) | 21 | 16.7 | 5.6 | 3.7 | 6.1 | 6.09 |
| a copy, tied to the fitted end keyframe | 21 | 13.7 | 4.8 | 4.1 | 6.6 | 6.08 |
| a copy of the real end page, end fitted | 23 | 11.7 | 5.0 | 4.4 | 6.8 | 6.11 |
| the end keyframes pinned to the real end pages | 21 | exact | 5.5 | 3.5 | 5.9 | 6.06 |
| pinned ends and fitted false pages | 23 | exact | 56.2 | 34.8 | 19.9 | 7.69 |
| fitted false pages | 23 | 91.9 | 56.2 | 34.8 | 19.9 | 7.69 |

- **A copy makes the end page worse than nothing, by 3 to 5 dB** (the white control agrees: 14.0 and 12.0 against 17.1). A copy does not stop the data conflicting; it asserts one more thing about the end, that the trajectory is flat across it, and the weights do not satisfy it. What the fitted false page has going for it is that it is solved from the data instead of assumed.
- **The version of the idea that works is to copy the end pages into the end keyframes** (`pin_ends=True`): the first and last keyframes hold the first and last pages themselves instead of fitted compromises, and only the others are fitted. The end pages are then stored as themselves at no cost in bytes, with no lever and nothing to go ill-conditioned, and the pages next to them are fitted a little worse: 0.03 dB in the whole stack at K/L = 0.75 and 0.3 dB at 0.25, where the two pinned keyframes are nearly a third of the seven.
- **Together they are the best of the two** (`--ghost-knots 1 --pin-ends`): the end pages exact and the four next to them freed. With fitted ends at K/L = 0.5 the end keyframe is only 30 dB from its page, which shows at 6 bits: 27.4 dB through the page codec against 31.2 pinned.

**F. Through the page codec, and at equal storage.** The `hybrid` codec page-codes every keyframe, the false pages included, and the end pages are combinations of large keyframes that partly cancel, so the gain had to be shown to survive storage. Qwen2.5-1.5B-Instruct, three roles averaged:

| K/L = 0.75 | bits/param | whole stack | page 0 | page 1 | page 2 | page 3 | page 4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4 bits, as shipped | 3.19 | 5.99 | 15.3 | 6.3 | 3.4 | 5.6 | 8.6 |
| 4 bits, pinned ends | 3.19 | 5.97 | 19.3 | 6.2 | 3.3 | 5.4 | 8.5 |
| 4 bits, false pages | 3.49 | 7.46 | 19.3 | 16.0 | 18.8 | 17.1 | 10.0 |
| 4 bits, as shipped, equal storage | 3.49 | 7.35 | 17.5 | 9.8 | 5.2 | 4.5 | 6.8 |
| 6 bits, as shipped | 4.69 | 6.14 | 17.4 | 6.5 | 3.5 | 5.7 | 8.8 |
| 6 bits, false pages | 5.13 | 7.71 | 31.2 | 27.9 | 29.5 | 20.0 | 10.5 |
| 6 bits, as shipped, equal storage | 5.13 | 7.56 | 21.7 | 10.2 | 5.3 | 4.6 | 6.9 |

- **The gain survives, to the page codec's own precision.** At 4 bits the end page and the three next to it go from 3 to 15 dB to 16 to 19 dB, the limit of a 4-bit page; at 6 bits to 20 to 31 dB. The middle is as it was.
- **At equal storage it is a wash, and the sign depends on the model.** The two keyframes that the false pages cost, spent on the natural spline instead, do as well: the false pages come out +0.11 to +0.15 dB ahead on the 1.5B at K/L = 0.75 (+0.05 to +0.07 at 0.5) and 0.15 dB behind on the 32B (0.08 at 0.5), alike through the three codecs. What the false pages do at a fixed size is move accuracy from the middle to the ends: on the 1.5B the middle gives up 2.5 dB for +79, +47, +30 and +16 dB on the four end pages.

**G. Qwen2.5-32B, 64 layers** (`results/v2_ends_qwen25-32b.json`, same three roles). The profile is the 1.5B's and cleaner. `layer_spline` at K/L = 0.75: the end pages go from 19.3 dB to 105.0, page 1 from 4.5 to 55.4, page 2 from 2.7 to 34.1 and page 3 from 6.7 to 20.5, the middle unchanged, for 50 keyframes against 48. Through 4-bit pages: 16.2 / 4.4 / 2.7 / 6.5 to 19.6 / 13.4 / 17.2 / 17.0 dB. Pinned ends cost the same sliver: 6.04 to 6.03 dB, and bring the end pages to the page codec's precision (19.6 dB at 4 bits, 31.5 at 6).

**H. Engineering.** (1) **Nothing in the archive format and nothing in WoEQ.** Both decoders build the spline from whatever `x_knots` the manifest lists, so false knots are a longer knot list and two more basis tensors. A hybrid trajectory with both options decodes bit for bit through `woeq_native` at the knots and within 3.7e-7 between them, where the shipped spline is within 1.1e-7: Python solves in float32, the module in float64. (2) **An archive that uses neither option is byte for byte what it was.** Seven configurations encoded at `HEAD` and with this change give the same payload and the same manifest text; `CodecConfig.to_dict()` and the trajectory metadata record `ghost_knots` and `pin_ends` only when they are set, which keeps the manifest the one WoEQ's encoder writes, and a test pins the twenty-six keys of the default. (3) **The runtime needs nothing either.** The 1.5B encoded at K/L = 0.5 with both options (2.71 bits/param, 132 s) loads with all seven groups carrying them, and the weights the runtime synthesizes, at the knots and between them, are the codec's own decode to the bit. Its greedy continuation is " not not not not not not not not". A model at K/L = 0.5 is a damaged model, as Session 24 records of depth compression; the shipped spline at the same ratio was not generated from here, and that damage is also why there is no model-level number. (4) **The guard was set twice, by measurement.** The first limit, 1e4, protected the float32 fit and let through K/L = 0.89, where a 4-bit archive cannot carry the levers; the range scan of section D moved it to 100. (5) Tests: 276 pass and 5 skip, the five that skipped before. 14 are new: the pure fit (false knots free the end pages; the fit is the same wherever the false knots sit, and a quadratic trajectory comes back exactly; pinned ends; every refusal including the ill-conditioned one), the codecs (manifest, payload, per-page gain, arc-length spacing, through 4- and 6-bit pages, refusal at ratio 1.0 and on a Chebyshev trajectory), a container round trip and the command line.

**I. Not measured.** No model-level run: an archive below ratio 1.0 is a damaged model, and the question these options answer, where a fixed number of keyframes does the least harm, is a per-tensor one. Two dense models of one family, leading 1024x1024 blocks of three roles; the expert groups of a mixture-of-experts model are identity trajectories and out of reach of both options by construction. The copy arms of section E are from a one-off script and are in the log only.
