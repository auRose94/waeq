"""Parameters that transformers assembles from several stored tensors: the stacked experts of a MoE layer."""
from __future__ import annotations

import shutil
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM

import waeq.piece_workers
import waeq.runtime
from waeq.container import WaeqReader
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
from waeq.runtime import EquationCausalLM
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


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return torch.nn.functional.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()


def _stacked_parameters(lm: EquationCausalLM) -> dict[str, torch.Tensor]:
    return {n: p.detach().clone() for n, p in lm.model.named_parameters() if n.endswith(("gate_up_proj", "down_proj"))}


def test_plan_lists_the_pieces_of_each_pattern_in_expert_order() -> None:
    plans = plan_merges(
        [("model.layers.0.mlp.experts.gate_up_proj", torch.Size([3, 8, 4])), ("model.layers.0.mlp.gate.weight", torch.Size([3, 4]))],
        [GATE_UP],
        _identity,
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
    def resolve(name: str) -> str:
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
        return None if name.endswith("experts.1.up_proj.weight") else name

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


# ---------------------------------------------------------------------------
# page curve records: WoEQ's Rust module does not read them yet, so this package decodes
# ---------------------------------------------------------------------------

RECORD_LOSSLESS = CodecConfig(
    codec="hybrid", trajectory_mode="spline", hybrid_sub_codec="spline_quantile",
    bits=4, num_knots=8, page_size=32, curve_record=67,
)


def _tiny_moe_record_archive(tmp_path: Path, *, num_experts: int = 4) -> Path:
    """The MoE archive whose matrices can carry a curve record: the expert pieces are widened
    past the `_tiny_moe_checkpoint` sizes, and pages of 32 give the smallest matrix of the
    model (64 x 64) the 128 pages it needs past the 103 where a 67-bit record starts to pay
    (a page of a handful of weights is single-signed, and its tails then straddle no zero,
    so the record refuses it -- as it should)."""
    pytest.importorskip("transformers.models.qwen3_moe")
    from transformers import AutoModelForCausalLM, Qwen3MoeConfig

    config = Qwen3MoeConfig(
        hidden_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        intermediate_size=128, moe_intermediate_size=128, num_experts=num_experts, num_experts_per_tok=2,
        vocab_size=96, tie_word_embeddings=False, bos_token_id=1, eos_token_id=2, pad_token_id=0,
    )
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(config)
    model_dir = tmp_path / "moe"
    checkpoint = {}
    for name, value in model.state_dict().items():
        prefix = None
        if name.endswith("gate_up_proj"):
            prefix = name[: len(name) - len("gate_up_proj")]
        elif name.endswith("down_proj"):
            prefix = name[: len(name) - len("down_proj")]
        if prefix is None:
            checkpoint[name] = value.contiguous()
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
    waeq_path = tmp_path / "moe_record.waeq"
    encode_safetensors_model(model_dir, waeq_path, RECORD_LOSSLESS, device="cpu")
    return waeq_path


class RecordingArchive:
    """Stands in for the Rust module's view of the archive, and remembers every ask."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.asked: list[str] = []
        self.decoded: list[str] = []
        monkeypatch.setattr(waeq.runtime, "_native_archive", lambda store: self)

    def unsupported(self, names):
        self.asked.extend(names)
        return []

    def shape(self, name):
        return torch.Size([1])

    def decode_into(self, name, out, dtype, workers=1, x=None):
        self.decoded.append(name)
        out.zero_()

    def decode_into_many(self, pieces, out, dtype, workers=1):
        self.decoded.extend(name for name, _ in pieces)
        out.zero_()


def _record_names() -> list[str]:
    return [
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.mlp.experts.0.gate_proj.weight",
        "model.embed_tokens.weight",
    ]


def test_a_record_archive_never_reaches_a_rust_decoder_that_reads_no_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tiny_hf_llama_factory
) -> None:
    """From a module that does not say it reads the page curve record (this one has no such
    word, as a module from before the record has none), a record blob is Python's, and the
    module is not even asked whether it reads it."""
    src_dir = tiny_hf_llama_factory(tmp_path / "src_model", tied=True)
    waeq_path = tmp_path / "record.waeq"
    encode_safetensors_model(src_dir, waeq_path, RECORD_LOSSLESS, device="cpu")
    native = RecordingArchive(monkeypatch)
    names = [
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.2.mlp.down_proj.weight",
        "model.embed_tokens.weight",
    ]
    with EquationCausalLM.from_waeq(waeq_path, device="cpu", dtype=torch.float32) as quick:
        got = {name: quick.store.synthesize_tensor(name, dtype=torch.float32) for name in names}
        for name in names:
            entry = quick.store.lookup(name)[0]
            assert waeq.runtime._carries_curve_record(entry), name
            # the gate keeps the entry from the module before anyone asks whether it reads it
            assert entry.name not in quick.store._native_reads, name
    assert not any(name in native.decoded for name in names), "the module decoded a record blob"
    with EquationCausalLM.from_waeq(waeq_path, device="cpu", dtype=torch.float32, decoder="python") as slow:
        for name in names:
            assert torch.equal(got[name], slow.store.synthesize_tensor(name, dtype=torch.float32)), name


def test_a_record_archive_reaches_a_rust_decoder_that_reads_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tiny_hf_llama_factory
) -> None:
    """Where the module says it reads the page curve record, as WoEQ's does with
    `reads_curve_records`, a record blob is the module's like any other: it is asked whether
    it reads the entry, and it decodes it."""
    monkeypatch.setattr(sys.modules[__name__], "reads_curve_records", lambda: True, raising=False)
    src_dir = tiny_hf_llama_factory(tmp_path / "src_model", tied=True)
    waeq_path = tmp_path / "record.waeq"
    encode_safetensors_model(src_dir, waeq_path, RECORD_LOSSLESS, device="cpu")
    native = RecordingArchive(monkeypatch)
    names = [
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.2.mlp.down_proj.weight",
        "model.embed_tokens.weight",
    ]
    with EquationCausalLM.from_waeq(waeq_path, device="cpu", dtype=torch.float32) as quick:
        decoded_as = []
        for name in names:
            entry = quick.store.lookup(name)[0]
            assert waeq.runtime._carries_curve_record(entry), name
            quick.store.synthesize_tensor(name, dtype=torch.float32)
            assert quick.store._native_reads[entry.name], name
            decoded_as.append(entry.member_names[0] if entry.kind == "trajectory" else entry.name)
    assert all(name in native.decoded for name in decoded_as), "the module decoded no record blob"


def _module_that_reads_records():
    """WoEQ's module where one is installed and it reads the page curve record, else None."""
    module = native_module()
    ask = getattr(module, "reads_curve_records", None) if module is not None else None
    return module if ask is not None and ask() else None


def test_the_installed_rust_module_decodes_a_record_archive_as_python_does(tmp_path: Path, tiny_hf_llama_factory) -> None:
    """With WoEQ's module installed, where it reads the page curve record: every tensor of a
    record archive it is asked for is the Python decoder's, to the bit, and none is left to
    Python for the record's sake. Skipped where no module is installed, or the one installed
    reads no record."""
    if _module_that_reads_records() is None:
        pytest.skip("no WoEQ module that reads the page curve record is installed")
    src_dir = tiny_hf_llama_factory(tmp_path / "src_model", tied=True)
    waeq_path = tmp_path / "record.waeq"
    encode_safetensors_model(src_dir, waeq_path, RECORD_LOSSLESS, device="cpu")
    with WaeqReader(waeq_path) as reader:
        carried = [entry for entry in reader.manifest.entries if waeq.runtime._carries_curve_record(entry)]
    names = [name for entry in carried for name in (entry.member_names if entry.kind == "trajectory" else (entry.name,))]
    assert carried
    with EquationCausalLM.from_waeq(waeq_path, device="cpu", dtype=torch.float32) as quick:
        got = {name: quick.store.synthesize_tensor(name, dtype=torch.float32) for name in names}
        assert all(quick.store._native_reads[entry.name] for entry in carried), "a record blob was left to Python"
    with EquationCausalLM.from_waeq(waeq_path, device="cpu", dtype=torch.float32, decoder="python") as slow:
        for name in names:
            assert torch.equal(got[name], slow.store.synthesize_tensor(name, dtype=torch.float32)), name


def test_a_stacked_expert_parameter_with_records_is_the_module_s_where_it_reads_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same through the path that fills a stacked parameter in place: with WoEQ's module
    installed, where it reads the page curve record, the pieces are the module's and what it
    gives is the Python loader's, to the bit. Skipped as the test before it is."""
    if _module_that_reads_records() is None:
        pytest.skip("no WoEQ module that reads the page curve record is installed")
    waeq_path = _tiny_moe_record_archive(tmp_path)
    filled: list[int] = []
    real_fill = waeq.runtime.native_fill

    def counting_fill(*args, **kwargs):
        filled.append(1)
        return real_fill(*args, **kwargs)

    monkeypatch.setattr(waeq.runtime, "native_fill", counting_fill)
    with EquationCausalLM.from_waeq(waeq_path, device="cpu", dtype=torch.float32) as lm:
        merged = _stacked_parameters(lm)
    assert len(filled) == 4, "the module filled no stacked parameter"
    with EquationCausalLM.from_waeq(waeq_path, device="cpu", dtype=torch.float32, decoder="python") as slow:
        python = _stacked_parameters(slow)
    for name, value in merged.items():
        assert torch.equal(value, python[name]), name


def test_a_stacked_expert_parameter_with_records_loads_in_python(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    waeq_path = _tiny_moe_record_archive(tmp_path)
    forked = _record_assemblies(monkeypatch)
    native = RecordingArchive(monkeypatch)
    with EquationCausalLM.from_waeq(waeq_path, device="cpu", dtype=torch.float32) as lm:
        merged = _stacked_parameters(lm)
    assert len(merged) == 4 and not any(param.is_meta for param in merged.values())
    assert forked == [False] * 4, "the pieces loaded in this process"
    # what the module decoded must be exactly what carries no record: norms, the router gate
    with WaeqReader(waeq_path) as reader:
        record_names = set()
        for entry in reader.manifest.entries:
            if waeq.runtime._carries_curve_record(entry):
                record_names.update(entry.member_names if entry.kind == "trajectory" else (entry.name,))
    assert record_names and not record_names.intersection(native.decoded), \
        "the module decoded a record piece"
    with EquationCausalLM.from_waeq(waeq_path, device="cpu", dtype=torch.float32, decoder="python") as slow:
        python = _stacked_parameters(slow)
    for name, value in merged.items():
        assert torch.equal(value, python[name]), name
