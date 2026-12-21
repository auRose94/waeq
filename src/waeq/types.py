"""Immutable data structures for Weights-as-Equations (waeq)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class CodecConfig:
    """Configuration for encoding tensors or cross-layer trajectories into equations.

    Attributes:
        codec: Primary codec identifier. One of:
            - "hybrid": cross-layer trajectory W(x) whose keyframes/coeffs use a per-page
              equation sub-codec ("quantile_curve", "spline_quantile", "dct_block", or "entropy_levels")
            - "quantile_curve": Chebyshev inverse-CDF curve per page + bit-packed coordinates
            - "spline_quantile": monotone PCHIP cubic Hermite inverse-CDF spline per page
            - "dct_block": blockwise 2D DCT-II transform + quantile-curve quantization
            - "entropy_levels": a float16 scale a page, one uniform grid of cells per tensor and
              their Huffman-coded indices; `bits` is then the mean code length asked for
            - "chebyshev": direct spatial per-page Chebyshev polynomial fit
            - "spline": direct spatial per-page natural cubic spline knot fit
            - "dct": index-free low-pass 2D DCT-II cosine equation
            - "layer_chebyshev": cross-layer Chebyshev trajectory W(x) across depth
            - "layer_spline": cross-layer natural cubic spline trajectory W(x) across depth
            - "passthrough": lossless fp16 storage
        bits: Coordinate/coefficient quantization bit-width (1..8). For "entropy_levels", the mean
            code length a weight is asked for, where `code_bits` is 0.
        code_bits: For "entropy_levels", the mean code length a weight is asked for, any positive
            number: the rates between the widths (4.219 is the 4.25 bits/param of a 4-bit archive
            with its page curves). 0 leaves it to `bits`. Recorded in the manifest only when set.
        degree: Polynomial degree for Chebyshev codecs (or curve degree in quantile_curve).
        page_size: Number of elements per 1D page (used by chebyshev, spline, quantile codecs).
        num_knots: Number of spline knots per page (for spline / spline_quantile).
        dct_keep_ratio: Fraction of 2D DCT coefficients retained for legacy low-pass `dct`.
        dct_block_size: Tile size B for blockwise 2D DCT-II (`dct_block`, e.g. 16 or 32).
        dct_page_layout: How `dct_block` coefficients are grouped into pages: "block_row"
            (block grid row by row) or "role_major" (same frequency role from all blocks per page).
        dct_curve: Per-page quantile curve used by `dct_block`: "auto" (pchip at >= 6 bits,
            chebyshev below), "pchip", or "chebyshev".
        trajectory_ratio: Fraction of layer count kept for cross-layer degree/knots (0 < r <= 1).
        trajectory_mode: Underlying cross-layer basis for hybrid ("spline" or "chebyshev").
        hybrid_sub_codec: Per-keyframe equation codec inside `hybrid`
            ("quantile_curve", "spline_quantile", "dct_block", or "entropy_levels").
        x_spacing: Page coordinates along the layer axis: "uniform" (x = layer index),
            "arc_length" (cumulative inter-layer L2 distance), or "chebyshev_lobatto"
            (cosine-spaced; required for well-conditioned Chebyshev depth fits at L > ~50).
        extrapolate: Out-of-domain spline evaluation ("clamp", "linear", or "cubic").
        ghost_knots: With 1 and a spline trajectory below ratio 1.0, a fitted false keyframe one
            page step beyond each end of the trajectory (at -1 and L). A natural spline is straight
            at its outer knots; the false pages take that condition instead of the first and last
            pages, which they reconstruct far better. Stored like the other keyframes (two more
            basis tensors).
        pin_ends: With a spline trajectory below ratio 1.0, the first and last keyframes hold the
            first and last pages themselves instead of fitted compromises, so the end pages are
            stored as themselves; the pages next to them are fitted a little worse.
        lloyd_iters: Number of Lloyd-Max centroid refinement steps before curve fitting.
        keep_1d_fp16: Store 1D tensors (norms, biases) losslessly in fp16.
        keep_embeddings_fp16: Optionally keep token embeddings and lm_head in fp16.
        keep_small_fp16: Store tensors of at most this many weights losslessly in fp16, as the
            1D ones are, whatever their shape; 0 for none.
        compensate: How the level of each weight is chosen, from the input statistics of its
            layer (needs calibration data when encoding):
            - "none": round to the nearest level of its page (default).
            - "gptq": column-wise error feedback; each column's rounding error is pushed onto
              the columns not yet quantized so the layer's output cancels it. Matrices of an
              identity trajectory or of a per-tensor codec, spline_quantile/quantile_curve pages
              or entropy_levels ones.
            - "imatrix": importance-weighted Lloyd-Max codebooks, weighted by diag(H) of the
              input second moments; no column loop. Not for entropy_levels, whose levels are
              not fitted.
            Only the level indices change, so decoding needs nothing extra; with entropy_levels
              the stream follows the cells, and its length moves by a little.
        gptq_blocksize: Columns processed per block in the lazy error-feedback update.
        gptq_damp: Damping added to the Hessian diagonal, as a fraction of its mean.
        gptq_act_order: Quantize columns by decreasing input energy instead of left to right.
        calibration: Name of the calibration set the input statistics came from (recorded).
        calibration_samples: Number of calibration sequences.
        calibration_length: Tokens per calibration sequence.
        calibration_seed: Seed for the calibration sequence offsets.
        calibration_layers_per_pass: Decoder layers whose statistics are collected per forward
            pass when the Hessian cache is on disk (0: all at once).
        curve_record: Page curve storage for the `spline_quantile` pages (and the PCHIP pages
            of `dct_block`): 0 (the default) stores each page's curve as float16 knots; a width
            from `waeq.codecs.curve_record.LAYOUTS` (67, 73 or 35) stores it as a page curve
            record instead. Recorded in the manifest only when set; a tensor whose pages cannot
            take the record keeps its float16 knots.
    """

    codec: str = "hybrid"
    bits: int = 4
    code_bits: float = 0.0
    degree: int = 7
    page_size: int = 512
    num_knots: int = 8
    dct_keep_ratio: float = 0.25
    dct_block_size: int = 16
    dct_page_layout: str = "block_row"
    dct_curve: str = "auto"
    trajectory_ratio: float = 1.0
    trajectory_mode: str = "spline"
    hybrid_sub_codec: str = "quantile_curve"
    x_spacing: str = "uniform"
    extrapolate: str = "linear"
    ghost_knots: int = 0
    pin_ends: bool = False
    lloyd_iters: int = 10
    keep_1d_fp16: bool = True
    keep_embeddings_fp16: bool = False
    compensate: str = "none"
    gptq_blocksize: int = 128
    gptq_damp: float = 0.01
    gptq_act_order: bool = False
    calibration: str = ""
    calibration_samples: int = 8
    calibration_length: int = 1024
    calibration_seed: int = 0
    calibration_layers_per_pass: int = 0
    curve_record: int = 0
    keep_small_fp16: int = 0

    def to_dict(self) -> dict[str, Any]:
        config = {
            "codec": self.codec,
            "bits": self.bits,
            "degree": self.degree,
            "page_size": self.page_size,
            "num_knots": self.num_knots,
            "dct_keep_ratio": self.dct_keep_ratio,
            "dct_block_size": self.dct_block_size,
            "dct_page_layout": self.dct_page_layout,
            "dct_curve": self.dct_curve,
            "trajectory_ratio": self.trajectory_ratio,
            "trajectory_mode": self.trajectory_mode,
            "hybrid_sub_codec": self.hybrid_sub_codec,
            "x_spacing": self.x_spacing,
            "extrapolate": self.extrapolate,
            "lloyd_iters": self.lloyd_iters,
            "keep_1d_fp16": self.keep_1d_fp16,
            "keep_embeddings_fp16": self.keep_embeddings_fp16,
            "compensate": self.compensate,
            "gptq_blocksize": self.gptq_blocksize,
            "gptq_damp": self.gptq_damp,
            "gptq_act_order": self.gptq_act_order,
            "calibration": self.calibration,
            "calibration_samples": self.calibration_samples,
            "calibration_length": self.calibration_length,
            "calibration_seed": self.calibration_seed,
            "calibration_layers_per_pass": self.calibration_layers_per_pass,
        }
        if self.code_bits > 0:
            # Left out at 0, so an archive that does not set it keeps the manifest it had.
            config["code_bits"] = self.code_bits
        if self.ghost_knots or self.pin_ends:
            # Left out when off, so an archive that does not use them keeps the manifest it
            # had, the one WoEQ's encoder writes.
            if self.ghost_knots:
                config["ghost_knots"] = self.ghost_knots
            if self.pin_ends:
                config["pin_ends"] = self.pin_ends
        if self.curve_record:
            # Left out at 0, so an archive that does not use it keeps the manifest it had.
            config["curve_record"] = self.curve_record
        if self.keep_small_fp16:
            # Left out at 0, so an archive that does not use it keeps the manifest it had.
            config["keep_small_fp16"] = self.keep_small_fp16
        return config

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CodecConfig:
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass(frozen=True)
class EncodedBlob:
    """Serialized payload for a single tensor equation or cross-layer trajectory equation."""

    name: str
    codec: str
    shape: tuple[int, ...]
    orig_dtype: str
    meta: dict[str, Any]
    arrays: dict[str, bytes]
    array_shapes: dict[str, tuple[int, ...]]
    array_dtypes: dict[str, str]

    @property
    def payload_bytes(self) -> int:
        return sum(len(b) for b in self.arrays.values())

    @property
    def source_fp16_bytes(self) -> int:
        numel = 1
        for d in self.shape:
            numel *= d
        return numel * 2


@dataclass(frozen=True)
class TensorMetrics:
    """Reconstruction and compression metrics for one tensor or layer group."""

    name: str
    codec: str
    numel: int
    source_fp16_bytes: int
    encoded_bytes: int
    rmse: float
    rel_l2: float
    max_abs_err: float
    cosine_sim: float
    snr_db: float

    @property
    def compression_ratio(self) -> float:
        return self.source_fp16_bytes / max(1, self.encoded_bytes)

    @property
    def bits_per_param(self) -> float:
        return (self.encoded_bytes * 8.0) / max(1, self.numel)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "codec": self.codec,
            "numel": self.numel,
            "source_fp16_bytes": self.source_fp16_bytes,
            "encoded_bytes": self.encoded_bytes,
            "compression_ratio": round(self.compression_ratio, 4),
            "bits_per_param": round(self.bits_per_param, 4),
            "rmse": self.rmse,
            "rel_l2": self.rel_l2,
            "max_abs_err": self.max_abs_err,
            "cosine_sim": self.cosine_sim,
            "snr_db": self.snr_db,
        }


@dataclass(frozen=True)
class XCalibrationSpot:
    """Calibrated X coordinate matching a physical layer tensor Y against trajectory W(x)."""

    layer_index: int
    expected_x: float
    found_x: float
    delta_x: float
    l2_err: float
    cosine_sim: float
    source_sha256: str
    recon_sha256: str
    exact_hash_match: bool


@dataclass(frozen=True)
class BlobIndexEntry:
    """Random-access offset table entry inside a .waeq container."""

    name: str
    kind: str  # "tensor" or "trajectory"
    codec: str
    shape: tuple[int, ...]
    orig_dtype: str
    meta: dict[str, Any]
    arrays: dict[str, dict[str, Any]]  # array_name -> {offset, length, shape, dtype}
    member_names: tuple[str, ...] = field(default_factory=tuple)

    @property
    def payload_bytes(self) -> int:
        return sum(int(info["length"]) for info in self.arrays.values())


@dataclass(frozen=True)
class ModelManifest:
    """Top-level manifest embedded in a .waeq archive."""

    format_version: str
    codec_config: CodecConfig
    model_config: dict[str, Any]
    tokenizer_files: dict[str, str]
    tied_weights: dict[str, str]
    entries: tuple[BlobIndexEntry, ...]
    total_params: int
    source_fp16_bytes: int
    payload_bytes: int
    sha256: str
    summary_metrics: dict[str, Any] = field(default_factory=dict)

    @property
    def compression_ratio(self) -> float:
        return self.source_fp16_bytes / max(1, self.payload_bytes)

    @property
    def bits_per_param(self) -> float:
        return (self.payload_bytes * 8.0) / max(1, self.total_params)
