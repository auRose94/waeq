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
              equation sub-codec ("quantile_curve", "spline_quantile", or "dct_block")
            - "quantile_curve": Chebyshev inverse-CDF curve per page + bit-packed coordinates
            - "spline_quantile": monotone PCHIP cubic Hermite inverse-CDF spline per page
            - "dct_block": blockwise 2D DCT-II transform + quantile-curve quantization
            - "chebyshev": direct spatial per-page Chebyshev polynomial fit
            - "spline": direct spatial per-page natural cubic spline knot fit
            - "dct": index-free low-pass 2D DCT-II cosine equation
            - "layer_chebyshev": cross-layer Chebyshev trajectory W(x) across depth
            - "layer_spline": cross-layer natural cubic spline trajectory W(x) across depth
            - "passthrough": lossless fp16 storage
        bits: Coordinate/coefficient quantization bit-width (1..8).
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
            ("quantile_curve", "spline_quantile", or "dct_block").
        x_spacing: Page coordinates along the layer axis: "uniform" (x = layer index),
            "arc_length" (cumulative inter-layer L2 distance), or "chebyshev_lobatto"
            (cosine-spaced; required for well-conditioned Chebyshev depth fits at L > ~50).
        extrapolate: Out-of-domain spline evaluation ("clamp", "linear", or "cubic").
        lloyd_iters: Number of Lloyd-Max centroid refinement steps before curve fitting.
        keep_1d_fp16: Store 1D tensors (norms, biases) losslessly in fp16.
        keep_embeddings_fp16: Optionally keep token embeddings and lm_head in fp16.
    """

    codec: str = "hybrid"
    bits: int = 4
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
    lloyd_iters: int = 10
    keep_1d_fp16: bool = True
    keep_embeddings_fp16: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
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
        }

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
