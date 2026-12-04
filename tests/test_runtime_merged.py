"""Parameters that transformers assembles from several stored tensors: the stacked experts of a MoE layer."""
from __future__ import annotations

import itertools
import math
import shutil
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM

import waeq.piece_workers
import waeq.runtime
from waeq.encoder import encode_safetensors_model
from waeq.eval import compare_source_vs_waeq
from waeq.native import native_module, plan_pieces, slot_offset
from waeq.merged_params import (
    MergeDeclaration,
    MergedParameter,
    assemble,
    merge_declarations,
    plan_merges,
    read_declaration,
)
from waeq.piece_workers import FORK_AVAILABLE, PieceWorkers, WorkersStalled
from waeq.runtime import EquationCausalLM, EquationEmbedding, _integer_buffer
from waeq.types import CodecConfig

# The control configuration of the full-model benchmark: near lossless at 8 bits
NEAR_LOSSLESS = CodecConfig(
    codec="hybrid", trajectory_mode="spline", hybrid_sub_codec="spline_quantile",
    bits=8, num_knots=8, page_size=512,
)
GATE_UP = MergeDeclaration(
    patterns=("mlp.experts.*.gate_proj.weight", "mlp.experts.*.up_proj.weight"),
    target="mlp.experts.gate_up_proj",
    join_dim=1,
)
DOWN = MergeDeclaration(patterns=("mlp.experts.*.down_proj.weight",), target="mlp.experts.down_proj", join_dim=None)
needs_fork = pytest.mark.skipif(not FORK_AVAILABLE, reason="forked piece workers need a platform with fork()")
needs_native = pytest.mark.skipif(native_module() is None, reason="WoEQ's Python module (woeq_native) is not installed")


def _identity(name: str) -> str:
    return name


def _per_expert(name: str) -> str | None:
    """Resolve as an archive with one tensor an expert does: the stacked parameter itself is not stored."""
    return None if name.endswith(("gate_up_proj", "down_proj")) else name


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return torch.nn.functional.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()


def _stacked_parameters(lm: EquationCausalLM) -> dict[str, torch.Tensor]:
    return {n: p.detach().clone() for n, p in lm.model.named_parameters() if n.endswith(("gate_up_proj", "down_proj"))}


def test_plan_lists_the_pieces_of_each_pattern_in_expert_order() -> None:
    plans = plan_merges(
        [("model.layers.0.mlp.experts.gate_up_proj", torch.Size([3, 8, 4])), ("model.layers.0.mlp.gate.weight", torch.Size([3, 4]))],
        [GATE_UP],
        _per_expert,
    )
    assert plans == [
        MergedParameter(
            target="model.layers.0.mlp.experts.gate_up_proj",
            sources=tuple(
                f"model.layers.0.mlp.experts.{expert}.{name}_proj.weight" for name in ("gate", "up") for expert in range(3)
            ),
            patterns=GATE_UP.patterns,
            join_dim=1,
        )
    ]
    assert plans[0].group_size == 3


def test_plan_maps_model_names_to_the_names_the_archive_uses() -> None:
    def resolve(name: str) -> str | None:
        if name.endswith("down_proj"):
            return None
        if name.startswith("model.layers."):
            return f"model.language_model.{name[len('model.'):]}"
        return name

    plans = plan_merges([("model.layers.1.mlp.experts.down_proj", torch.Size([2, 4, 3]))], [DOWN], resolve)
    assert plans[0].sources == (
        "model.language_model.layers.1.mlp.experts.0.down_proj.weight",
        "model.language_model.layers.1.mlp.experts.1.down_proj.weight",
    )


def test_plan_names_the_pieces_an_archive_lacks() -> None:
    def resolve(name: str) -> str | None:
        return None if name.endswith(("experts.1.up_proj.weight", "gate_up_proj")) else name

    with pytest.raises(ValueError, match=r"'model\.layers\.0\.mlp\.experts\.gate_up_proj'.*experts\.1\.up_proj\.weight"):
        plan_merges([("model.layers.0.mlp.experts.gate_up_proj", torch.Size([2, 4, 2]))], [GATE_UP], resolve)


def test_assemble_stacks_each_pattern_and_joins_them() -> None:
    plan = MergedParameter("p.gate_up_proj", tuple(f"{kind}{expert}" for kind in "gu" for expert in range(3)), GATE_UP.patterns, 1)
    pieces = {name: torch.full((3, 2), 100.0 * (name[0] == "u") + int(name[1])) for name in plan.sources}
    out = assemble(plan, torch.Size([3, 6, 2]), pieces.__getitem__, device="cpu", dtype=torch.float32)
    assert out.shape == (3, 6, 2)
    for expert in range(3):
        assert (out[expert, :3] == expert).all()
        assert (out[expert, 3:] == 100 + expert).all()

    stacked = MergedParameter("p.down_proj", ("d0", "d1", "d2"), DOWN.patterns, None)
    out = assemble(stacked, torch.Size([3, 2, 4]), lambda name: torch.full((2, 4), float(name[1])), device="cpu", dtype=torch.float32)
    for expert in range(3):
        assert (out[expert] == expert).all()


def test_assemble_refuses_pieces_that_do_not_fit_the_parameter() -> None:
    stacked = MergedParameter("p.down_proj", ("a", "b"), DOWN.patterns, None)
    with pytest.raises(ValueError, match="'p.down_proj'.*expects 4 along axis 2"):
        assemble(stacked, torch.Size([2, 3, 4]), lambda name: torch.zeros(3, 5), device="cpu", dtype=torch.float32)

    joined = MergedParameter("p.gate_up_proj", ("g0", "g1", "u0", "u1"), GATE_UP.patterns, 1)
    # the two gate pieces differ in width along the joined axis
    with pytest.raises(ValueError, match="differ in width"):
        assemble(joined, torch.Size([2, 5, 2]), lambda name: torch.zeros(3 if name != "g1" else 2, 2), device="cpu", dtype=torch.float32)
    # the groups leave part of the joined axis empty
    with pytest.raises(ValueError, match="fill 4 of axis 1, which holds 5"):
        assemble(joined, torch.Size([2, 5, 2]), lambda name: torch.zeros(2, 2), device="cpu", dtype=torch.float32)


def test_a_converter_of_another_shape_is_not_a_declaration() -> None:
    class Concatenate:
        dim = 0

    class FusedAttention:
        source_patterns = ["self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight"]
        target_patterns = "self_attn.query_key_value.weight"
        operations = [Concatenate()]

    assert read_declaration(FusedAttention()) is None


# --- a parameter the checkpoint keeps in shards, and a parameter it keeps stacked ---------------
SHARDED = MergeDeclaration(
    patterns=("ngram_embedding.shard_*.weight",),
    target="ngram_embedding.weight",
    join_dim=None,
    axis=0,
    count_attribute="split_ngram_parts",
)


def test_plan_leaves_a_parameter_the_archive_stores_whole_alone() -> None:
    # A stock Qwen3-MoE or Qwen4 checkpoint keeps a layer's experts stacked, under the name the model uses.
    parameters = [("model.layers.0.mlp.experts.gate_up_proj", torch.Size([2, 4, 2]))]
    assert plan_merges(parameters, [GATE_UP], _identity) == []
    whole = ("model.layers.1.ple.ple_embedding.ngram_embedding.weight", torch.Size([6, 2]))
    assert plan_merges([whole], [SHARDED], _identity) == []


def test_a_converter_that_lays_shards_end_to_end_is_a_declaration() -> None:
    class Concatenate:
        dim = 0
        num_shards_attribute = "split_ngram_parts"

    class NGramEmbedding:
        source_patterns = "ngram_embedding.shard_*.weight"
        target_patterns = "ngram_embedding.weight"
        operations = [Concatenate()]

    declaration = read_declaration(NGramEmbedding())
    assert declaration == SHARDED
    assert declaration.concatenated and not GATE_UP.concatenated
    # several patterns joined by one operation are not shards of one tensor
    class Several:
        source_patterns = ["a.*.weight", "b.*.weight"]
        target_patterns = "joined.weight"
        operations = [Concatenate()]

    assert read_declaration(Several()) is None


def test_plan_counts_the_shards_from_the_config_or_the_archive() -> None:
    shards = tuple(f"model.layers.1.ple.ple_embedding.ngram_embedding.shard_{part}.weight" for part in range(3))
    parameter = ("model.layers.1.ple.ple_embedding.ngram_embedding.weight", torch.Size([6, 2]))
    stored = set(shards)

    def resolve(name: str) -> str | None:
        return name if name in stored else None

    plans = plan_merges([parameter], [SHARDED], resolve, lambda declaration, name: 3)
    assert plans == [MergedParameter(parameter[0], shards, SHARDED.patterns, None, 0)]
    assert plans[0].concatenated and plans[0].group_size == 3
    # without a count, the archive is asked for shard after shard
    assert plan_merges([parameter], [SHARDED], resolve) == plans

    with pytest.raises(ValueError, match="from 4 stored tensors, and the archive lacks 1 of them.*shard_3"):
        plan_merges([parameter], [SHARDED], resolve, lambda declaration, name: 4)
    with pytest.raises(ValueError, match="from 2 shards, and the archive has one more.*shard_2"):
        plan_merges([parameter], [SHARDED], resolve, lambda declaration, name: 2)
    with pytest.raises(ValueError, match="said to be assembled from 0 shards"):
        plan_merges([parameter], [SHARDED], resolve, lambda declaration, name: 0)
    with pytest.raises(ValueError, match=r"shards of '.*shard_\*\.weight', and the archive has none"):
        plan_merges([parameter], [SHARDED], lambda name: None)
    across = MergeDeclaration(patterns=("p.shard_*.weight",), target="p", join_dim=None, axis=1)
    with pytest.raises(ValueError, match="'p' has 1 axes; its shards would be laid along axis 1"):
        plan_merges([("p", torch.Size([6]))], [across], lambda name: None)


def test_assemble_lays_the_shards_end_to_end() -> None:
    plan = MergedParameter("p", ("a", "b", "c"), SHARDED.patterns, None, 0)
    pieces = {"a": torch.zeros(2, 3), "b": torch.ones(3, 3), "c": torch.full((1, 3), 2.0)}
    out = assemble(plan, torch.Size([6, 3]), pieces.__getitem__, device="cpu", dtype=torch.float32)
    assert out[:, 0].tolist() == [0.0, 0.0, 1.0, 1.0, 1.0, 2.0]
    # along the second axis
    across = MergedParameter("p", ("a", "b"), SHARDED.patterns, None, 1)
    pieces = {"a": torch.zeros(2, 3), "b": torch.ones(2, 2)}
    out = assemble(across, torch.Size([2, 5]), pieces.__getitem__, device="cpu", dtype=torch.float32)
    assert out[0].tolist() == [0.0, 0.0, 0.0, 1.0, 1.0] and out[1].tolist() == out[0].tolist()


def test_assemble_refuses_shards_that_do_not_fill_the_parameter() -> None:
    plan = MergedParameter("p", ("a", "b"), SHARDED.patterns, None, 0)
    with pytest.raises(ValueError, match="'p' do not fit it: shards fill 6 of axis 0, which holds 4"):
        assemble(plan, torch.Size([4, 2]), lambda name: torch.ones(3, 2), device="cpu", dtype=torch.float32)
    with pytest.raises(ValueError, match="'p' do not fit it: a shard is \\(2, 3\\), the parameter expects 2 along axis 1"):
        assemble(plan, torch.Size([4, 2]), lambda name: torch.ones(2, 3), device="cpu", dtype=torch.float32)
    with pytest.raises(ValueError, match="'p' do not fit it: a shard has shape \\(2,\\), the parameter has 2 axes"):
        assemble(plan, torch.Size([4, 2]), lambda name: torch.ones(2), device="cpu", dtype=torch.float32)
    with pytest.raises(ValueError, match="'p' fill 4 of axis 0, which holds 5"):
        assemble(plan, torch.Size([5, 2]), lambda name: torch.ones(2, 2), device="cpu", dtype=torch.float32)


def _distinct_pieces(plan: MergedParameter) -> tuple[Callable[[str], torch.Tensor], dict[str, torch.Tensor]]:
    """A piece function holding a different value for every piece, and the values."""
    values = {name: torch.full((3, 2), float(index)) for index, name in enumerate(plan.sources)}
    return values.__getitem__, values


@needs_fork
def test_forked_workers_fill_the_slots_of_the_sequential_result(monkeypatch: pytest.MonkeyPatch) -> None:
    plan = MergedParameter("p.gate_up_proj", tuple(f"{kind}{expert}" for kind in "gu" for expert in range(12)), GATE_UP.patterns, 1)
    synthesize, _ = _distinct_pieces(plan)
    shape = torch.Size([12, 6, 2])
    sequential = assemble(plan, shape, synthesize, device="cpu", dtype=torch.float32)
    # piece i is expert i % 12, and its pattern decides which half of axis 1 it fills
    for index in range(len(plan.sources)):
        assert (sequential[index % 12, 3 * (index // 12) : 3 * (index // 12 + 1)] == float(index)).all()

    with PieceWorkers(synthesize, 4) as workers:
        # the parent forgets the piece function after the fork: only the children can fill anything now
        monkeypatch.setattr(waeq.piece_workers, "_piece", None)
        filled = assemble(plan, shape, synthesize, device="cpu", dtype=torch.float32, workers=workers)
    assert torch.equal(filled, sequential)
    assert not filled.is_shared(), "the model must not keep a file in shared memory alive for every layer"


@needs_fork
def test_forked_workers_report_a_failed_piece() -> None:
    plan = MergedParameter("p.down_proj", tuple(f"d{expert}" for expert in range(8)), DOWN.patterns, None)

    def synthesize(name: str) -> torch.Tensor:
        if name == "d5":
            raise KeyError(name)
        return torch.full((2, 4), 1.0)

    with PieceWorkers(synthesize, 3) as workers, pytest.raises(KeyError, match="d5"):
        assemble(plan, torch.Size([8, 2, 4]), synthesize, device="cpu", dtype=torch.float32, workers=workers)

    def too_wide(name: str) -> torch.Tensor:
        return torch.full((2, 5 if name == "d6" else 4), 1.0)

    with PieceWorkers(too_wide, 3) as workers, pytest.raises(ValueError, match="'p.down_proj'.*expects 4 along axis 2"):
        assemble(plan, torch.Size([8, 2, 4]), too_wide, device="cpu", dtype=torch.float32, workers=workers)


def _tiny_moe_config(num_experts: int):
    pytest.importorskip("transformers.models.qwen3_moe")
    from transformers import Qwen3MoeConfig

    return Qwen3MoeConfig(
        hidden_size=32, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        intermediate_size=64, moe_intermediate_size=16, num_experts=num_experts, num_experts_per_tok=2,
        vocab_size=96, tie_word_embeddings=False, bos_token_id=1, eos_token_id=2, pad_token_id=0,
    )


def _tiny_moe_checkpoint(model_dir: Path, *, num_experts: int = 4) -> Path:
    """Save a tiny Qwen3-MoE the way its checkpoints are saved: one tensor per expert."""
    config = _tiny_moe_config(num_experts)
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(config)
    if not any(name.endswith("experts.gate_up_proj") for name in model.state_dict()):
        pytest.skip("this transformers version keeps one module per expert")
    checkpoint = {}
    for name, value in model.state_dict().items():
        prefix = None
        if name.endswith("gate_up_proj"):
            prefix = name[: len(name) - len("gate_up_proj")]
        elif name.endswith("down_proj"):
            prefix = name[: len(name) - len("down_proj")]
        if prefix is None:
            checkpoint[name] = value
        elif name.endswith("gate_up_proj"):
            for expert in range(num_experts):
                gate, up = value[expert].chunk(2, dim=0)
                checkpoint[f"{prefix}{expert}.gate_proj.weight"] = gate.contiguous()
                checkpoint[f"{prefix}{expert}.up_proj.weight"] = up.contiguous()
        else:
            for expert in range(num_experts):
                checkpoint[f"{prefix}{expert}.down_proj.weight"] = value[expert].contiguous()
    model_dir.mkdir(parents=True, exist_ok=True)
    config.to_json_file(model_dir / "config.json")
    save_file(checkpoint, str(model_dir / "model.safetensors"))
    return model_dir


def _record_assemblies(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    """Record, for every assembly the loader runs, whether forked processes were asked to fill it."""
    forked: list[bool] = []
    real_assemble = waeq.runtime.assemble

    def recording_assemble(*args, **kwargs):
        forked.append(kwargs.get("workers") is not None)
        return real_assemble(*args, **kwargs)

    monkeypatch.setattr(waeq.runtime, "assemble", recording_assemble)
    return forked


def test_transformers_declares_the_stacked_experts_of_qwen3_moe() -> None:
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(_tiny_moe_config(4))
    if not any(name.endswith("experts.gate_up_proj") for name in model.state_dict()):
        pytest.skip("this transformers version keeps one module per expert")
    declarations = merge_declarations(model)
    assert {(d.target, d.join_dim) for d in declarations} >= {("mlp.experts.gate_up_proj", 1), ("mlp.experts.down_proj", None)}
    gate_up = next(d for d in declarations if d.target == "mlp.experts.gate_up_proj")
    assert gate_up.patterns == ("mlp.experts.*.gate_proj.weight", "mlp.experts.*.up_proj.weight")


def test_loader_assembles_stacked_experts_from_one_tensor_per_expert(tmp_path: Path) -> None:
    src_dir = _tiny_moe_checkpoint(tmp_path / "moe")
    waeq_path = tmp_path / "moe.waeq"
    encode_safetensors_model(src_dir, waeq_path, NEAR_LOSSLESS, device="cpu")

    parity = compare_source_vs_waeq(src_dir, waeq_path, [torch.arange(1, 49).reshape(4, 12)], device="cpu")
    # before this the loader refused the archive: `experts.gate_up_proj` is stored under no name it knew
    assert parity.mean_logit_cos > 0.999
    assert abs(parity.waeq_ppl.perplexity / parity.source_ppl.perplexity - 1.0) < 0.01

    # every expert lands in its own slot, gate before up
    checkpoint = load_file(str(src_dir / "model.safetensors"))
    with EquationCausalLM.from_waeq(waeq_path, device="cpu", dtype=torch.float32) as lm:
        merged = _stacked_parameters(lm)
        assert len(merged) == 4 and not any(param.is_meta for param in merged.values())
        for name, param in merged.items():
            layer = name.split(".")[2]
            for expert in range(4):
                stored = f"model.layers.{layer}.mlp.experts.{expert}"
                if name.endswith("gate_up_proj"):
                    gate, up = param[expert].chunk(2, dim=0)
                    assert _cosine(gate, checkpoint[f"{stored}.gate_proj.weight"]) > 0.999
                    assert _cosine(up, checkpoint[f"{stored}.up_proj.weight"]) > 0.999
                    # a slot filled from the wrong tensor would show it: distinct random weights are orthogonal
                    assert abs(_cosine(gate, checkpoint[f"{stored}.up_proj.weight"])) < 0.5
                    assert abs(_cosine(gate, checkpoint[f"model.layers.{layer}.mlp.experts.{(expert + 1) % 4}.gate_proj.weight"])) < 0.5
                else:
                    assert _cosine(param[expert], checkpoint[f"{stored}.down_proj.weight"]) > 0.999


def test_loader_names_the_expert_an_archive_lacks(tmp_path: Path) -> None:
    src_dir = _tiny_moe_checkpoint(tmp_path / "moe")
    lacking = tmp_path / "lacking"
    lacking.mkdir()
    for path in src_dir.iterdir():
        if path.name != "model.safetensors":
            shutil.copy(path, lacking / path.name)
    state = load_file(str(src_dir / "model.safetensors"))
    del state["model.layers.0.mlp.experts.1.up_proj.weight"]
    save_file(state, str(lacking / "model.safetensors"))
    waeq_path = tmp_path / "lacking.waeq"
    encode_safetensors_model(lacking, waeq_path, NEAR_LOSSLESS, device="cpu")

    with pytest.raises(ValueError, match=r"experts\.gate_up_proj.*experts\.1\.up_proj\.weight"):
        EquationCausalLM.from_waeq(waeq_path, device="cpu")


@needs_fork
def test_loader_gives_the_same_experts_on_any_number_of_workers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src_dir = _tiny_moe_checkpoint(tmp_path / "moe", num_experts=8)
    waeq_path = tmp_path / "moe.waeq"
    encode_safetensors_model(src_dir, waeq_path, NEAR_LOSSLESS, device="cpu")
    forked = _record_assemblies(monkeypatch)

    filled = []
    for workers in (1, 4):
        with EquationCausalLM.from_waeq(waeq_path, device="cpu", dtype=torch.float32, workers=workers, decoder="python") as lm:
            assert lm.store.workers == workers
            filled.append(_stacked_parameters(lm))
    assert len(filled[0]) == 4 and forked == [False] * 4 + [True] * 4
    for name, value in filled[0].items():
        assert torch.equal(value, filled[1][name]), name
        assert not value.is_shared()


@needs_fork
def test_loader_finishes_in_this_process_when_the_workers_stall(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src_dir = _tiny_moe_checkpoint(tmp_path / "moe")
    waeq_path = tmp_path / "moe.waeq"
    encode_safetensors_model(src_dir, waeq_path, NEAR_LOSSLESS, device="cpu")
    checkpoint = load_file(str(src_dir / "model.safetensors"))
    forked = _record_assemblies(monkeypatch)

    def stalled(self, *args, **kwargs):
        raise WorkersStalled("no result from 4 processes in 60 s (simulated)")

    monkeypatch.setattr(PieceWorkers, "fill", stalled)
    with pytest.warns(UserWarning, match="remaining stacked parameters load in this process"):
        with EquationCausalLM.from_waeq(waeq_path, device="cpu", dtype=torch.float32, workers=4, decoder="python") as lm:
            merged = _stacked_parameters(lm)
    # the first parameter went to the processes and failed; all four were then filled here
    assert forked == [True] + [False] * 4
    assert all(_cosine(merged[n][0], checkpoint[f"model.layers.{n.split('.')[2]}.mlp.experts.0.down_proj.weight"]) > 0.999
               for n in merged if n.endswith("down_proj"))


def test_loader_without_fork_decodes_the_experts_in_this_process(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src_dir = _tiny_moe_checkpoint(tmp_path / "moe")
    waeq_path = tmp_path / "moe.waeq"
    encode_safetensors_model(src_dir, waeq_path, NEAR_LOSSLESS, device="cpu")
    checkpoint = load_file(str(src_dir / "model.safetensors"))
    forked = _record_assemblies(monkeypatch)
    monkeypatch.setattr(waeq.runtime, "FORK_AVAILABLE", False)

    with EquationCausalLM.from_waeq(waeq_path, device="cpu", dtype=torch.float32, workers=4, decoder="python") as lm:
        merged = _stacked_parameters(lm)
        assert lm.store.workers == 4
    assert forked == [False] * 4
    assert all(_cosine(merged[n][0], checkpoint[f"model.layers.{n.split('.')[2]}.mlp.experts.0.down_proj.weight"]) > 0.999
               for n in merged if n.endswith("down_proj"))


def test_loader_finds_the_expert_pieces_of_a_checkpoint_named_like_a_multimodal_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A multimodal wrapper stores its text tensors as `model.language_model....`; the model says `model.layers...`."""
    src_dir = _tiny_moe_checkpoint(tmp_path / "moe")
    state = load_file(str(src_dir / "model.safetensors"))
    save_file(
        {f"model.language_model.{name[len('model.'):]}" if name.startswith("model.") else name: value for name, value in state.items()},
        str(src_dir / "model.safetensors"),
    )
    waeq_path = tmp_path / "prefixed.waeq"
    encode_safetensors_model(src_dir, waeq_path, NEAR_LOSSLESS, device="cpu")

    # the renaming transformers registers for such a checkpoint: checkpoint key -> key of the model
    def renamer(model):
        return lambda key: f"model.{key.removeprefix('model.language_model.')}" if key.startswith("model.language_model.") else key

    monkeypatch.setattr(waeq.runtime, "_checkpoint_key_renamer", renamer)

    checkpoint = load_file(str(src_dir / "model.safetensors"))
    workers = 4 if FORK_AVAILABLE else 1
    with EquationCausalLM.from_waeq(waeq_path, device="cpu", dtype=torch.float32, workers=workers, decoder="python") as lm:
        merged = {n: p for n, p in lm.model.named_parameters() if n.endswith(("gate_up_proj", "down_proj"))}
        assert len(merged) == 4 and not any(param.is_meta for param in merged.values())
        for name, param in merged.items():
            layer = name.split(".")[2]
            for expert in range(4):
                stored = f"model.language_model.layers.{layer}.mlp.experts.{expert}"
                if name.endswith("gate_up_proj"):
                    gate, up = param[expert].chunk(2, dim=0)
                    assert _cosine(gate, checkpoint[f"{stored}.gate_proj.weight"]) > 0.999
                    assert _cosine(up, checkpoint[f"{stored}.up_proj.weight"]) > 0.999
                else:
                    assert _cosine(param[expert], checkpoint[f"{stored}.down_proj.weight"]) > 0.999


# --- the Rust decoder of WoEQ -------------------------------------------------------------------------
def test_pieces_are_placed_where_the_assembly_puts_them() -> None:
    joined = MergedParameter("p.gate_up_proj", tuple(f"{kind}{expert}" for kind in "gu" for expert in range(3)), GATE_UP.patterns, 1)
    pieces = plan_pieces(joined, torch.Size([3, 6, 2]), lambda name: (3, 2))
    assert pieces == [(f"{kind}{expert}", 12 * expert + 6 * (kind == "u")) for kind in "gu" for expert in range(3)]
    stacked = MergedParameter("p.down_proj", ("d0", "d1", "d2"), DOWN.patterns, None)
    assert plan_pieces(stacked, torch.Size([3, 2, 4]), lambda name: (2, 4)) == [("d0", 0), ("d1", 8), ("d2", 16)]
    # a third axis: the slot starts at row `offset` of the expert, a whole row of 10 further per unit
    assert slot_offset(torch.Size([2, 3, 10]), 1, 1, 4) == 30 + 40


def test_pieces_are_checked_like_the_assembly() -> None:
    stacked = MergedParameter("p.down_proj", ("a", "b"), DOWN.patterns, None)
    with pytest.raises(ValueError, match=r"'p\.down_proj'.*expects 4 along axis 2"):
        plan_pieces(stacked, torch.Size([2, 3, 4]), lambda name: (3, 5))
    with pytest.raises(ValueError, match=r"a piece has shape \(3,\), the parameter has 3 axes"):
        plan_pieces(stacked, torch.Size([2, 3, 4]), lambda name: (3,))
    joined = MergedParameter("p.gate_up_proj", ("g0", "g1", "u0", "u1"), GATE_UP.patterns, 1)
    with pytest.raises(ValueError, match="differ in width"):
        plan_pieces(joined, torch.Size([2, 5, 2]), lambda name: (3 if name != "g1" else 2, 2))
    with pytest.raises(ValueError, match="fill 4 of axis 1, which holds 5"):
        plan_pieces(joined, torch.Size([2, 5, 2]), lambda name: (2, 2))
    # a join that interleaves the rows of two patterns is left to the Python assembly
    elsewhere = MergedParameter("p.joined", ("a0", "b0"), ("*.a", "*.b"), 2)
    with pytest.raises(ValueError, match="joined along axis 2, which does not place them contiguously"):
        plan_pieces(elsewhere, torch.Size([1, 4, 2]), lambda name: (4, 1))


def _tiny_moe_archive(tmp_path: Path, *, num_experts: int = 4) -> Path:
    src_dir = _tiny_moe_checkpoint(tmp_path / "moe", num_experts=num_experts)
    waeq_path = tmp_path / "moe.waeq"
    encode_safetensors_model(src_dir, waeq_path, NEAR_LOSSLESS, device="cpu")
    return waeq_path


def test_loader_keeps_to_python_when_the_rust_decoder_cannot_read_the_pieces(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    waeq_path = _tiny_moe_archive(tmp_path)
    forked = _record_assemblies(monkeypatch)

    class FakeArchive:
        """Stands in for the Rust module's view of the archive: it reads none of the pieces."""

        def unsupported(self, names):
            return names[:1]

    monkeypatch.setattr(waeq.runtime, "_native_archive", lambda store: FakeArchive())
    with pytest.warns(UserWarning, match="the Rust decoder does not read 1 of the stacked experts' stored pieces, 'model.layers.0.mlp.experts.0.gate_proj.weight'"):
        with EquationCausalLM.from_waeq(waeq_path, device="cpu", dtype=torch.float32) as lm:
            merged = _stacked_parameters(lm)
    assert forked == [False] * 4
    assert len(merged) == 4 and not any(param.is_meta for param in merged.values())


def test_loader_refuses_the_rust_decoder_that_is_not_installed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    waeq_path = _tiny_moe_archive(tmp_path)
    monkeypatch.setattr(waeq.runtime, "native_module", lambda: None)
    with pytest.raises(ImportError, match="woeq_native"):
        EquationCausalLM.from_waeq(waeq_path, device="cpu", decoder="native")
    with pytest.raises(ValueError, match="decoder must be one of auto, native, python"):
        EquationCausalLM.from_waeq(waeq_path, device="cpu", decoder="rust")


@needs_native
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_loader_fills_stacked_experts_with_the_rust_decoder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype) -> None:
    waeq_path = _tiny_moe_archive(tmp_path, num_experts=8)
    forked = _record_assemblies(monkeypatch)
    with EquationCausalLM.from_waeq(waeq_path, device="cpu", dtype=dtype, decoder="python") as lm:
        python = _stacked_parameters(lm)

    for decoder in ("auto", "native"):
        forked.clear()
        with EquationCausalLM.from_waeq(waeq_path, device="cpu", dtype=dtype, workers=3, decoder=decoder) as lm:
            native = _stacked_parameters(lm)
            assert lm.store.decoder == decoder and lm.store.workers == 3
        assert forked == [], "the Rust decoder fills the parameters without the Python assembly"
        assert native.keys() == python.keys()
        for name, value in native.items():
            assert torch.equal(value, python[name]), name
            assert not value.is_shared()


@needs_native
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_dense_weights_are_synthesized_by_the_rust_decoder(tmp_path: Path, dtype: torch.dtype) -> None:
    waeq_path = _tiny_moe_archive(tmp_path)
    names = [
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.1.mlp.experts.0.down_proj.weight",
        "model.embed_tokens.weight",
    ]
    with EquationCausalLM.from_waeq(waeq_path, device="cpu", dtype=dtype, decoder="python") as slow:
        expected = {name: slow.store.synthesize_tensor(name, dtype=dtype) for name in names}
    with EquationCausalLM.from_waeq(waeq_path, device="cpu", dtype=dtype) as quick:
        for name in names:
            got = quick.store.synthesize_tensor(name, dtype=dtype)
            assert got.dtype == dtype, name
            assert torch.equal(got, expected[name]), name
        entries = [quick.store.lookup(name)[0].name for name in names]
        assert all(quick.store._native_reads.get(entry) for entry in entries), "each came through the module"


@needs_native
def test_a_depth_between_layers_is_left_to_python(tmp_path: Path) -> None:
    waeq_path = _tiny_moe_archive(tmp_path)
    name = "model.layers.0.self_attn.q_proj.weight"
    with EquationCausalLM.from_waeq(waeq_path, device="cpu", dtype=torch.float32) as quick:
        entry = quick.store.lookup(name)[0].name
        between = quick.store.synthesize_tensor(name, dtype=torch.float32, x_override=0.5)
        assert entry not in quick.store._native_reads, "a depth between two knots is no place for the module"
        on_knot = quick.store.synthesize_tensor(name, dtype=torch.float32, x_override=1.0)
    with EquationCausalLM.from_waeq(waeq_path, device="cpu", dtype=torch.float32, decoder="python") as slow:
        expected = slow.store.synthesize_tensor(name, dtype=torch.float32, x_override=0.5)
        other_layer = slow.store.synthesize_tensor(name, dtype=torch.float32, x_override=1.0)
    assert quick.store._native_reads.get(entry) is True, "on a knot the module takes it"
    assert torch.equal(between, expected)
    # Asked for the other layer's depth, it is the other layer's matrix that comes out.
    assert torch.equal(on_knot, other_layer)


def test_a_tensor_the_rust_decoder_cannot_read_is_synthesized_in_python(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    waeq_path = _tiny_moe_archive(tmp_path)
    name = "model.layers.0.self_attn.q_proj.weight"

    class FakeArchive:
        """Stands in for the Rust module's view of the archive: it reads nothing."""

        def unsupported(self, names):
            return names

    monkeypatch.setattr(waeq.runtime, "_native_archive", lambda store: FakeArchive())
    with pytest.warns(UserWarning, match="the Rust decoder does not read"):
        with EquationCausalLM.from_waeq(waeq_path, device="cpu", dtype=torch.float32) as quick:
            got = quick.store.synthesize_tensor(name, dtype=torch.float32)
            assert quick.store._native_reads.get(quick.store.lookup(name)[0].name) is False
    with EquationCausalLM.from_waeq(waeq_path, device="cpu", dtype=torch.float32, decoder="python") as slow:
        assert torch.equal(got, slow.store.synthesize_tensor(name, dtype=torch.float32))


# --- integer buffers: what the model computes, never a float16 copy rounded back ------------------
class _Float16Store:
    """Stands in for a weight store: what it holds are the float16 copies an archive keeps of 1-D tensors."""

    def __init__(self, tensors: dict[str, torch.Tensor]):
        self.tensors = tensors
        self.reader = SimpleNamespace(path="fake.waeq")

    def has_tensor(self, name: str) -> bool:
        return name in self.tensors

    def synthesize_tensor(self, name: str, device=None, dtype=torch.float32):
        return self.tensors[name].to(dtype)


class _Buffers(nn.Module):
    """A module with an integer buffer its owner may compute, beside a parameter that must survive."""

    def __init__(self):
        super().__init__()
        self.register_buffer("offsets", torch.zeros(3, dtype=torch.int64))
        self.weight = nn.Parameter(torch.ones(2))


class _Owner(nn.Module):
    def __init__(self, offsets):
        super().__init__()
        self.inner = _Buffers()
        self.offsets = offsets

    def _init_weights(self, module):
        if module is self.inner and self.offsets is not None:
            module.offsets.copy_(torch.tensor(self.offsets, dtype=torch.int64))


def test_an_integer_buffer_is_what_the_model_computes() -> None:
    cpu = torch.device("cpu")
    values = [0, 160_003_584, 1 << 40]
    model = _Owner(values)
    # the archive's float16 copy of these is rounded, and past its range
    stored = torch.tensor(values, dtype=torch.int64).float().half()
    assert not torch.equal(stored.long(), torch.tensor(values))
    value = _integer_buffer(
        model, model.inner, "inner", "offsets", torch.empty(3, dtype=torch.int64, device="meta"), _Float16Store({"inner.offsets": stored}), device=cpu
    )
    assert torch.equal(value, torch.tensor(values))
    assert torch.equal(model.inner.weight.detach(), torch.ones(2)), "the parameter beside the buffer is as it was"
    assert model.inner.weight.requires_grad

    # a buffer the model leaves alone: an exact copy from the archive, zeros without one
    for name, keep, expected in (("inner.untouched", {"inner.untouched": torch.tensor([3.0, 2048.0], dtype=torch.float16)}, [3, 2048]), ("inner.untouched", {}, [0, 0])):
        model = _Owner(None)
        meta = torch.empty(2, dtype=torch.int64, device="meta")
        got = _integer_buffer(model, model.inner, "inner", "untouched", meta, _Float16Store(keep), device=cpu)
        assert got.dtype == torch.int64 and got.tolist() == expected

    # one the model leaves alone and the archive's copy has lost, as a value past the range of float16: refused
    model = _Owner(None)
    meta = torch.empty(2, dtype=torch.int64, device="meta")
    overflowed = torch.tensor([3.0, 65536.0], dtype=torch.float16)
    assert torch.isinf(overflowed[1])
    with pytest.raises(ValueError, match="'inner.untouched' is an integer buffer of _Owner that the model does not compute"):
        _integer_buffer(model, model.inner, "inner", "untouched", meta, _Float16Store({"inner.untouched": overflowed}), device=cpu)


# --- Qwen4: experts stored stacked, an embedding in shards, integer buffers ------------------------
def _tiny_qwen4_config():
    pytest.importorskip("transformers.models.qwen4_moe")
    from transformers.models.qwen4_moe import Qwen4MoeConfig, Qwen4MoeTextConfig, Qwen4MoeVisionConfig

    text = Qwen4MoeTextConfig(
        vocab_size=256, hidden_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        linear_key_head_dim=16, linear_value_head_dim=16, linear_num_key_heads=2, linear_num_value_heads=4,
        moe_intermediate_size=32, shared_expert_intermediate_size=32, num_experts=8, num_experts_per_tok=2,
        hc_count=4, hc_lowrank=16, ple_layer_ids=[2], heads_per_ngram=2, ngram_vocab_size_base=800,
        make_ngram_vocab_size_divisible_by=64, split_ngram_parts=4, seed=7,
        tie_word_embeddings=False, bos_token_id=1, eos_token_id=2,
    )
    # the head offsets run past 2048, which is as far as float16 holds an integer
    assert max(
        sum(next(n for n in itertools.count(base) if all(n % d for d in range(2, math.isqrt(n) + 1))) for base in [800 + 1] * heads)
        for heads in [1, 2, 3]
    ) > 2048
    config = Qwen4MoeConfig(text_config=text, vision_config=Qwen4MoeVisionConfig())
    config.architectures = ["Qwen4MoeForCausalLM"]
    return config


def _tiny_qwen4_checkpoint(model_dir: Path) -> Path:
    """A tiny Qwen4 the way Qwen publishes it: the text model under `model.language_model`, a layer's
    experts stacked, the n-gram embedding in shards, its integer buffers as integers."""
    config = _tiny_qwen4_config()
    parts = config.text_config.split_ngram_parts
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(config)
    checkpoint = {}
    for name, value in model.state_dict().items():
        if name.startswith("model."):
            name = f"model.language_model.{name[len('model.'):]}"
        if name.endswith("ngram_embedding.weight"):
            rows = value.shape[0] // parts
            for part in range(parts):
                checkpoint[f"{name[:-len('weight')]}shard_{part}.weight"] = value[part * rows : (part + 1) * rows]
        else:
            checkpoint[name] = value
    model_dir.mkdir(parents=True, exist_ok=True)
    config.to_json_file(model_dir / "config.json")
    save_file(checkpoint, str(model_dir / "model.safetensors"))
    return model_dir


def test_transformers_declares_the_ngram_embedding_of_qwen4_in_shards() -> None:
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(_tiny_qwen4_config())
    declarations = merge_declarations(model)
    sharded = [d for d in declarations if d.concatenated]
    assert len(sharded) == 1
    assert (sharded[0].target, sharded[0].axis, sharded[0].count_attribute) == ("ngram_embedding.weight", 0, "split_ngram_parts")
    assert sharded[0].patterns == ("ngram_embedding.shard_*.weight",)
    assert {(d.target, d.join_dim) for d in declarations} >= {("mlp.experts.gate_up_proj", 1), ("mlp.experts.down_proj", None)}


def test_loader_reads_a_qwen4_checkpoint(tmp_path: Path) -> None:
    src_dir = _tiny_qwen4_checkpoint(tmp_path / "qwen4")
    waeq_path = tmp_path / "qwen4.waeq"
    encode_safetensors_model(src_dir, waeq_path, NEAR_LOSSLESS, device="cpu")

    parity = compare_source_vs_waeq(src_dir, waeq_path, [torch.arange(1, 33).reshape(2, 16)], device="cpu")
    assert parity.mean_logit_cos > 0.999
    assert abs(parity.waeq_ppl.perplexity / parity.source_ppl.perplexity - 1.0) < 0.01

    state = load_file(str(src_dir / "model.safetensors"))
    stored = "model.language_model.layers.1.ple.ple_embedding."
    with EquationCausalLM.from_waeq(waeq_path, device="cpu", dtype=torch.float32) as lm:
        ple = lm.model.model.layers[1].ple.ple_embedding
        # the embedding is never held: the rows asked for are its shards' rows, as decoding them
        # whole would give them
        embedding = ple.ngram_embedding
        assert isinstance(embedding, EquationEmbedding) and embedding.weight.device.type == "cpu"
        assert embedding.weight.numel() == 0 and embedding.shards is not None
        rows = embedding.num_embeddings // 4
        ask = torch.tensor([0, rows - 1, rows, 2 * rows + 5, 3 * rows + 7, 4 * rows - 1, 0])
        whole = torch.cat(
            [lm.store.synthesize_tensor(f"{stored}ngram_embedding.shard_{part}.weight", dtype=torch.float32) for part in range(4)]
        )
        assert torch.equal(embedding(ask), whole[ask])
        # rows of an ordinary matrix, scattered and at both ends of a page
        name = "model.layers.0.linear_attn.in_proj_qkv.weight"
        ask = torch.tensor([63, 0, 7, 8, 31, 9])
        assert torch.equal(lm.store.synthesize_rows(name, ask, dtype=torch.float32), lm.store.synthesize_tensor(name, dtype=torch.float32)[ask])
        # the rotary frequencies are the source's: the module is rebuilt on the text model's config
        source_buffers = dict(AutoModelForCausalLM.from_pretrained(src_dir, dtype=torch.float32).named_buffers())
        for name, buf in lm.model.named_buffers():
            assert torch.equal(buf, source_buffers[name]), name
        for part in range(4):
            assert _cosine(whole[part * rows : (part + 1) * rows], state[f"{stored}ngram_embedding.shard_{part}.weight"]) > 0.999
        # the experts are stacked as the checkpoint stacks them
        experts = lm.model.model.layers[0].mlp.experts
        assert _cosine(experts.gate_up_proj, state["model.language_model.layers.0.mlp.experts.gate_up_proj"]) > 0.999
        # the integer buffers are the source's, which the archive's float16 copies are not
        for name in ("ngram_heads_offsets", "ngram_heads_vocab_sizes", "layer_multipliers"):
            assert torch.equal(getattr(ple, name), state[f"{stored}{name}"]), name
        # the offsets are past what float16 holds exactly and the multipliers past its range
        for name in ("ngram_heads_offsets", "layer_multipliers"):
            assert not torch.equal(lm.store.synthesize_tensor(f"{stored}{name}", dtype=torch.float32).long(), state[f"{stored}{name}"]), name
