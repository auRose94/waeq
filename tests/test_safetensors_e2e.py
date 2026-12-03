"""End-to-end integration tests: F16 SafeTensors HF checkpoint -> .waeq -> EquationCausalLM."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from waeq.container import WaeqReader
from waeq.encoder import encode_safetensors_model
from waeq.eval import compare_source_vs_waeq
from waeq.runtime import EquationCausalLM, EquationLinear
from waeq.safetensors_io import SafeTensorsModelSource, group_layer_tensors, parse_layer_key
from waeq.types import CodecConfig
from waeq.verify import verify_archive_against_source


def test_parse_layer_key_and_grouping() -> None:
    assert parse_layer_key("model.layers.3.self_attn.q_proj.weight") == (
        "model.layers",
        3,
        "self_attn.q_proj.weight",
    )
    assert parse_layer_key("model.language_model.layers.20.self_attn.o_proj.weight") == (
        "model.language_model.layers",
        20,
        "self_attn.o_proj.weight",
    )
    assert parse_layer_key("model.visual.blocks.5.attn.proj.weight") == (
        "model.visual.blocks",
        5,
        "attn.proj.weight",
    )
    assert parse_layer_key("transformer.h.0.attn.c_attn.weight") == (
        "transformer.h",
        0,
        "attn.c_attn.weight",
    )
    assert parse_layer_key("model.embed_tokens.weight") is None

    shapes = {
        "model.embed_tokens.weight": (128, 64),
        "model.layers.0.self_attn.q_proj.weight": (64, 64),
        "model.layers.1.self_attn.q_proj.weight": (64, 64),
        "model.layers.0.input_layernorm.weight": (64,),
        "model.layers.1.input_layernorm.weight": (64,),
        # Hybrid alternating-shape layers (e.g. GLM-5.3-Flash linear vs full attention)
        "model.language_model.layers.0.self_attn.o_proj.weight": (64, 128),
        "model.language_model.layers.1.self_attn.o_proj.weight": (64, 128),
        "model.language_model.layers.3.self_attn.o_proj.weight": (64, 256),
        "model.language_model.layers.7.self_attn.o_proj.weight": (64, 256),
    }
    groups, standalone = group_layer_tensors(shapes, min_dim=2)
    assert "model.layers.*.self_attn.q_proj.weight" in groups
    assert "model.language_model.layers.*.self_attn.o_proj.weight[64x128]" in groups
    assert "model.language_model.layers.*.self_attn.o_proj.weight[64x256]" in groups
    assert "model.embed_tokens.weight" in standalone
    assert "model.layers.0.input_layernorm.weight" in standalone


def test_sharded_safetensors_loader_and_tied_detection(tmp_path: Path, tiny_hf_llama_factory) -> None:
    src_dir = tiny_hf_llama_factory(tmp_path / "sharded_llama", tied=True, sharded=True)
    source = SafeTensorsModelSource(src_dir)
    assert source.tied_weights == {"lm_head.weight": "model.embed_tokens.weight"}
    assert "model.layers.0.self_attn.q_proj.weight" in source.tensor_names
    t = source.get_tensor("model.layers.0.self_attn.q_proj.weight")
    assert t.shape == (64, 64)
    assert t.dtype == torch.float16


def test_passthrough_waeq_exact_logit_parity(tmp_path: Path, tiny_hf_llama_factory) -> None:
    src_dir = tiny_hf_llama_factory(tmp_path / "llama_src", tied=True)
    waeq_path = tmp_path / "llama_pass.waeq"

    report = encode_safetensors_model(
        src_dir,
        waeq_path,
        CodecConfig(codec="passthrough"),
        device="cpu",
    )
    assert report.manifest.summary_metrics["global_rmse"] < 1e-6

    batches = [torch.tensor([[1, 3, 4, 5, 6, 7, 8, 9]], dtype=torch.long)]
    parity = compare_source_vs_waeq(src_dir, waeq_path, batches, device="cpu")
    assert parity.mean_logit_mae < 1e-3
    assert parity.mean_logit_cos > 0.99999
    assert parity.top1_agreement == 1.0


@pytest.mark.parametrize("residency", ["compact", "disk_stream"])
def test_hybrid_waeq_compresses_and_generates_tokens(tmp_path: Path, residency: str, tiny_hf_llama_factory) -> None:
    src_dir = tiny_hf_llama_factory(tmp_path / f"llama_{residency}", tied=True)
    waeq_path = tmp_path / f"llama_{residency}.waeq"

    cfg = CodecConfig(
        codec="hybrid",
        trajectory_mode="spline",
        trajectory_ratio=1.0,
        bits=4,
        degree=7,
        page_size=256,
    )
    report = encode_safetensors_model(src_dir, waeq_path, cfg, device="cpu")
    assert report.manifest.compression_ratio > 3.2
    assert report.manifest.bits_per_param < 5.0
    assert report.manifest.summary_metrics["weighted_cosine_sim"] > 0.994

    # Parity check against FP16 source
    batches = [torch.tensor([[1, 3, 4, 5, 6, 7, 8, 9, 10]], dtype=torch.long)]
    parity = compare_source_vs_waeq(src_dir, waeq_path, batches, device="cpu")
    assert parity.mean_logit_cos > 0.97
    assert parity.fp16_bytes_per_equation_byte > 3.0

    # Load standalone .waeq (without touching src_dir!) and generate tokens
    with EquationCausalLM.from_waeq(
        waeq_path,
        device="cpu",
        residency=residency,
        verify_checksum=True,
    ) as lm:
        # Confirm linear layers were replaced with zero-persistent-weight EquationLinear modules
        eq_mods = [m for m in lm.model.modules() if isinstance(m, EquationLinear)]
        assert len(eq_mods) > 0
        for m in eq_mods:
            assert not hasattr(m, "weight")

        # Continuous cross-layer trajectory evaluation at fractional layer x = 1.5
        w_mid = lm.eval_layer_trajectory("model.layers.*.self_attn.q_proj.weight", 1.5)
        assert w_mid.shape == (64, 64)

        # Standard greedy generation using bundled tokenizer
        res = lm.generate("once upon a time", max_new_tokens=8, do_sample=False)
        assert res.generated_tokens > 0
        assert res.synthesis_stats["synthesis_calls"] > 0
        assert res.synthesis_stats["fp16_bytes_per_equation_byte"] > 3.0

        # Time-varying continuous interpolation schedule over generation steps
        res_interp = lm.generate(
            "once upon a time",
            max_new_tokens=4,
            do_sample=False,
            layer_x_fn=lambda step, layer_idx: max(0.0, min(3.0, layer_idx + 0.1 * step)),
        )
        assert res_interp.generated_tokens > 0

        # Virtual-depth interpolation (mid-page spaces) & phantom-page extrapolation
        inp = torch.tensor([[1, 3, 4, 5, 6]], dtype=torch.long)
        logits_std = lm.forward(inp, use_cache=False).logits
        logits_vstd = lm.forward_virtual_depth(inp, [0.0, 1.0, 2.0, 3.0])
        assert torch.allclose(logits_vstd, logits_std, atol=1e-4)

        logits_mid = lm.forward_virtual_depth(
            inp,
            [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
            residual_scales=[0.5] * 7,
        )
        assert logits_mid.shape == logits_std.shape

        logits_extrap = lm.forward_virtual_depth(
            inp,
            [-0.5, 0.0, 1.0, 2.0, 3.0, 3.5],
            extrapolate="linear",
        )
        assert logits_extrap.shape == logits_std.shape

        # Weight memoization: a repeated pass under the same schedule synthesizes nothing
        # and reproduces the logits exactly.
        lm.store.stats.reset()
        lm.forward_virtual_depth(inp, [0.0, 1.0, 2.0, 3.0], cache_weights=True)
        first_pass_calls = lm.store.stats.synthesis_calls
        lm.store.stats.reset()
        logits_memo = lm.forward_virtual_depth(inp, [0.0, 1.0, 2.0, 3.0], cache_weights=True)
        assert first_pass_calls > 0
        assert lm.store.stats.synthesis_calls == 0
        assert torch.allclose(logits_memo, logits_std, atol=1e-4)
        lm.set_weight_caching(False)

        # The decoded-basis and weight caches must reproduce the uncached path exactly.
        schedule = [0.0, 1.5, 2.0, 3.0]
        plain = lm.forward_virtual_depth(inp, schedule, cache_weights=False, cache_basis=False)
        cached = lm.forward_virtual_depth(inp, schedule, cache_weights=True, cache_basis=True)
        assert torch.allclose(plain, cached, atol=1e-4)
        lm.set_weight_caching(False)
        lm.store.release_decoded_basis()


class _SwappedSource:
    """Stand-in checkpoint reader that serves one tensor from somewhere else."""

    def __init__(self, inner: SafeTensorsModelSource, name: str) -> None:
        self.inner = inner
        self.name = name
        self.tensor_names = inner.tensor_names

    def get_tensor(self, name: str, device: str = "cpu") -> torch.Tensor:
        t = self.inner.get_tensor(name, device)
        if name == self.name:
            return torch.randn_like(t.float()).to(t.dtype)
        return t


def test_verify_archive_against_its_source(tmp_path: Path, tiny_hf_llama_factory) -> None:
    src_dir = tiny_hf_llama_factory(tmp_path / "src_model", tied=True)
    archive = tmp_path / "hybrid.waeq"
    encode_safetensors_model(
        str(src_dir), str(archive),
        CodecConfig(codec="hybrid", hybrid_sub_codec="spline_quantile", bits=6, page_size=64),
        device="cpu", compute_metrics=False,
    )
    source = SafeTensorsModelSource(src_dir)
    with WaeqReader(archive) as reader:
        results = verify_archive_against_source(reader, source)
    trajectories = [r for r in results if r.kind == "trajectory"]
    assert trajectories and all(r.ok for r in results)
    assert max(r.max_abs_dx for r in trajectories) < 0.01
    assert min(r.min_cosine for r in trajectories) > 0.98
    assert all(r.hash_matches == 0 for r in trajectories)  # a lossy codec never hashes equal
    # 1D norms and biases are stored as-is (bit-exact); the 2D embedding is page-coded.
    standalone = {r.name: r for r in results if r.kind == "tensor"}
    one_d = [n for n in standalone if len(source.tensor_shapes[n]) == 1]
    assert one_d and all(standalone[n].hash_matches == 1 for n in one_d)
    assert standalone["model.embed_tokens.weight"].hash_matches == 0
    assert standalone["model.embed_tokens.weight"].min_cosine > 0.98

    # A page that is not from this checkpoint fails its group and is reported at member index 1.
    victim = trajectories[0]
    with WaeqReader(archive) as reader:
        swapped = _SwappedSource(source, reader.get_entry(victim.name).member_names[1])
        assert verify_archive_against_source(reader, swapped, max_groups=1)[0].name == victim.name
        bad = next(r for r in verify_archive_against_source(reader, swapped) if r.name == victim.name)
    assert not bad.ok
    assert bad.misplaced[0][0] == 1 and bad.misplaced[0][2] < 0.5

    # A trajectory too large for the basis budget is skipped, not silently passed.
    with WaeqReader(archive) as reader:
        tiny_budget = verify_archive_against_source(reader, source, basis_budget_bytes=16)
    assert all(r.skipped_reason and "budget" in r.skipped_reason for r in tiny_budget if r.kind == "trajectory")
    assert all(r.ok for r in tiny_budget if r.kind == "tensor")
