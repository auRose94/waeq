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

