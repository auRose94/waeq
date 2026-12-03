"""Weights-as-Equations (waeq): analytic curve & cross-layer trajectory quantization."""
from waeq.codecs import (
    ALL_CODECS,
    calibrate_trajectory_x_spots,
    decode_tensor,
    decode_trajectory_all,
    decode_trajectory_at,
    encode_tensor,
    encode_trajectory,
    is_trajectory_codec,
)
from waeq.container import WaeqReader, WaeqWriter
from waeq.encoder import EncodeReport, encode_safetensors_model
from waeq.eval import ParityReport, PerplexityResult, benchmark_codecs_on_source, compare_source_vs_waeq
from waeq.runtime import EquationCausalLM, EquationEmbedding, EquationLinear, EquationWeightStore, GenerationResult
from waeq.types import (
    BlobIndexEntry,
    CodecConfig,
    EncodedBlob,
    ModelManifest,
    TensorMetrics,
    XCalibrationSpot,
)
from waeq.verify import GroupVerification, verify_archive_against_source

__all__ = [
    "ALL_CODECS",
    "BlobIndexEntry",
    "CodecConfig",
    "EncodeReport",
    "EncodedBlob",
    "EquationCausalLM",
    "EquationEmbedding",
    "EquationLinear",
    "EquationWeightStore",
    "GenerationResult",
    "GroupVerification",
    "ModelManifest",
    "ParityReport",
    "PerplexityResult",
    "TensorMetrics",
    "WaeqReader",
    "WaeqWriter",
    "XCalibrationSpot",
    "benchmark_codecs_on_source",
    "calibrate_trajectory_x_spots",
    "compare_source_vs_waeq",
    "verify_archive_against_source",
    "decode_tensor",
    "decode_trajectory_all",
    "decode_trajectory_at",
    "encode_safetensors_model",
    "encode_tensor",
    "encode_trajectory",
    "is_trajectory_codec",
]
