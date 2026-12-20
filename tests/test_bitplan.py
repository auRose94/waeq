"""Mixed precision: per-matrix output-error profiles and budgeted bit allocation."""
from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import pytest
import torch

from waeq.bitplan import (
    TensorSensitivity,
    budget_for_average,
    bytes_for,
    curve_bits_for,
    describe_plan,
    edge_layer_plan,
    equivalent_uniform_width,
    expected_error,
    load_bit_plan,
    measure_sensitivities,
    plan_bit_widths,
    sensitivities_from_json,
    sensitivities_to_json,
    tensor_output_error,
)
from waeq.cli import main as cli_main
from waeq.compensate import PageQuantizer
from waeq.container import WaeqReader
from waeq.encoder import encode_safetensors_model
from waeq.runtime import EquationCausalLM
from waeq.types import CodecConfig

WIDTHS = (3, 4, 5, 6)


def _sensitivities(seed: int, count: int = 4, convex: bool = True) -> list[TensorSensitivity]:
    g = torch.Generator().manual_seed(seed)
    out = []
    for i in range(count):
        scale = float(torch.rand(1, generator=g)) * 10 + 0.1
        noise = 1.0 if convex else float(torch.rand(1, generator=g)) * 0.6 + 0.7
        error = {b: scale * (4.0 ** -(b - WIDTHS[0])) * (noise if b != WIDTHS[0] else 1.0) for b in WIDTHS}
        out.append(TensorSensitivity(name=f"m{i}", params=int(torch.randint(1, 2000, (1,), generator=g)), output_error=error))
    return out


def _brute_force(sensitivities, budget: float) -> float:
    best = float("inf")
    for combo in itertools.product(*[s.bit_widths for s in sensitivities]):
        if sum(bytes_for(s.params, b) for s, b in zip(sensitivities, combo)) <= budget + 1e-9:
            best = min(best, sum(s.output_error[b] for s, b in zip(sensitivities, combo)))
    return best


def _cost(plan, sensitivities) -> float:
    return sum(bytes_for(s.params, plan[s.name]) for s in sensitivities)


def _error(plan, sensitivities) -> float:
    return sum(s.output_error[plan[s.name]] for s in sensitivities)


def test_plan_is_within_budget_and_at_or_near_the_optimum() -> None:
    for seed in range(6):
        sens = _sensitivities(seed, count=4, convex=True)
        lo = _cost({s.name: WIDTHS[0] for s in sens}, sens)
        hi = _cost({s.name: WIDTHS[-1] for s in sens}, sens)
        for frac in (0.1, 0.3, 0.5, 0.7, 0.9):
            budget = lo + frac * (hi - lo)
            plan = plan_bit_widths(sens, budget_bytes=budget)
            assert _cost(plan, sens) <= budget + 1e-6, (seed, frac)
            assert _error(plan, sens) <= _brute_force(sens, budget) * 1.02 + 1e-12, (seed, frac)
    # non-convex profiles: still inside the budget, never more than 5% from the best combination
    for seed in range(6):
        sens = _sensitivities(seed, count=4, convex=False)
        lo = _cost({s.name: WIDTHS[0] for s in sens}, sens)
        hi = _cost({s.name: WIDTHS[-1] for s in sens}, sens)
        budget = lo + 0.5 * (hi - lo)
        plan = plan_bit_widths(sens, budget_bytes=budget)
        assert _cost(plan, sens) <= budget + 1e-6
        assert _error(plan, sens) <= _brute_force(sens, budget) * 1.05 + 1e-12


def test_plan_moves_bits_to_where_the_error_is() -> None:
    # one matrix is a hundred times more sensitive than the other nine
    sens = [TensorSensitivity(f"m{i}", 1000, {b: (100.0 if i == 0 else 1.0) * 4.0 ** -(b - 3) for b in WIDTHS})
            for i in range(10)]
    plan = plan_bit_widths(sens, budget_bytes=budget_for_average(sens, 4.25))
    assert plan["m0"] == WIDTHS[-1]
    assert _cost(plan, sens) <= budget_for_average(sens, 4.25) + 1e-6
    assert expected_error(plan, sens) < expected_error({s.name: 4 for s in sens}, sens)


def test_plan_extremes() -> None:
    sens = _sensitivities(1)
    assert plan_bit_widths(sens, budget_bytes=float("inf")) == {s.name: 6 for s in sens}
    # a budget below the narrowest encoding is refused
    with pytest.raises(ValueError, match="below"):
        plan_bit_widths(sens, budget_bytes=bytes_for(sum(s.params for s in sens), 3) * 0.9)
    with pytest.raises(ValueError, match="same bit widths"):
        plan_bit_widths(sens + [TensorSensitivity("x", 1, {4: 1.0})], budget_bytes=1e9)
    with pytest.raises(ValueError, match="negative"):
        plan_bit_widths(sens, budget_bytes=-1.0)
    assert plan_bit_widths([], budget_bytes=10) == {}


def test_edge_layer_plan_and_describe() -> None:
    names = [f"model.layers.{i}.self_attn.q_proj.weight" for i in range(5)] + ["model.embed_tokens.weight"]
    plan = edge_layer_plan(names, base_bits=4, fine_bits=6, first=1, last=1)
    assert plan["model.layers.0.self_attn.q_proj.weight"] == 6
    assert plan["model.layers.4.self_attn.q_proj.weight"] == 6
    assert plan["model.layers.2.self_attn.q_proj.weight"] == 4
    assert "model.embed_tokens.weight" not in plan  # only decoder-layer matrices are planned
    sens = [TensorSensitivity(n, 10, {4: 1.0, 6: 0.1}) for n in names if n in plan]
    d = describe_plan(plan, sens)
    assert d["tensors_per_width"] == {"4": 3, "6": 2} and d["average_bits"] == 4.8
    assert d["params_per_width"] == {"4": 30, "6": 20}
    assert d["expected_output_error"] == pytest.approx(3 * 1.0 + 2 * 0.1)
    # 3.2 lies between uniform 4 bits (5.0) and uniform 6 bits (0.5), linear in log error
    assert d["equivalent_uniform_width"] == pytest.approx(4 + 2 * math.log(3.2 / 5.0) / math.log(0.5 / 5.0))
    assert describe_plan(plan)["expected_output_error"] is None  # no profiles, no prediction
    assert describe_plan(plan, params={n: 10 for n in plan})["average_bits"] == pytest.approx(4.8)  # counts without a profile
    assert describe_plan(plan)["equivalent_uniform_width"] is None
    assert describe_plan({})["average_bits"] is None


def test_equivalent_uniform_width_interpolates_in_log_error() -> None:
    sens = [TensorSensitivity(f"m{i}", 100, {b: 100.0 * 4.0 ** -(b - 3) for b in WIDTHS}) for i in range(3)]
    uniform = {b: expected_error({s.name: b for s in sens}, sens) for b in WIDTHS}
    for b in WIDTHS:
        assert equivalent_uniform_width(uniform[b], sens) == pytest.approx(float(b))
    # halfway in log error between 4 and 5 bits: the error falls 4x per bit, so that is 4.5 bits
    assert equivalent_uniform_width(math.sqrt(uniform[4] * uniform[5]), sens) == pytest.approx(4.5)
    # beyond the measured range the end slope is extended
    assert equivalent_uniform_width(uniform[6] / 4, sens) == pytest.approx(7.0)
    assert equivalent_uniform_width(uniform[3] * 4, sens) == pytest.approx(2.0)
    assert equivalent_uniform_width(0.0, sens) is None and equivalent_uniform_width(1.0, []) is None
    # a profile that does not fall with width has no width to name
    assert equivalent_uniform_width(1.5, [TensorSensitivity("m", 1, {3: 1.0, 4: 2.0})]) is None
    assert equivalent_uniform_width(1.0, [TensorSensitivity("m", 1, {4: 1.0})]) is None


def test_output_error_falls_with_width_and_scales_with_the_normalization() -> None:
    torch.manual_seed(1)
    weight = torch.randn(8, 64) * 0.05
    x = torch.randn(500, 64)
    hessian = x.T @ x  # a sum over tokens
    config = CodecConfig(hybrid_sub_codec="spline_quantile", page_size=32)
    profile = tensor_output_error(weight, hessian, hessian_tokens=500, config=config, bit_widths=WIDTHS)
    assert [profile[b] for b in WIDTHS] == sorted(profile.values(), reverse=True)
    half = tensor_output_error(weight, hessian, hessian_tokens=1000, config=config, bit_widths=WIDTHS)
    for b in WIDTHS:
        assert half[b] == pytest.approx(profile[b] / 2)
    # the formula itself, on the 3-bit entry: 1/2 tr(dW (H / tokens) dW^T), nearest rounding
    q = PageQuantizer(weight, CodecConfig(hybrid_sub_codec="spline_quantile", page_size=32, bits=3))
    d = q.value(q.assign(weight, q.page_ids_all()), q.page_ids_all()) - weight
    manual = 0.5 * float(((d @ (hessian / 500)) * d).sum())
    assert profile[3] == pytest.approx(manual, rel=1e-5)
    # the same weight, measured against a mean-squared output 1/100 the size (the scaling law the plan relies on)
    slow = tensor_output_error(weight, hessian / 100, hessian_tokens=500, config=config, bit_widths=WIDTHS)
    for b in WIDTHS:
        assert slow[b] == pytest.approx(profile[b] / 100)


def test_output_error_matches_the_mean_squared_output_of_the_actual_input() -> None:
    torch.manual_seed(2)
    weight = torch.randn(16, 64) * 0.05
    x = torch.randn(300, 64)
    q = PageQuantizer(weight, CodecConfig(hybrid_sub_codec="spline_quantile", page_size=32, bits=4))
    d = q.value(q.assign(weight, q.page_ids_all()), q.page_ids_all()) - weight
    error = tensor_output_error(weight, x.T @ x, hessian_tokens=300,
                                config=CodecConfig(hybrid_sub_codec="spline_quantile", page_size=32), bit_widths=(4,))
    direct = 0.5 * float(((x @ d.T) ** 2).sum()) / 300
    assert error[4] == pytest.approx(direct, rel=1e-4)


def test_json_round_trip_of_sensitivities() -> None:
    sens = _sensitivities(3)
    again = sensitivities_from_json(sensitivities_to_json(sens))
    assert again == sens
    assert set(sensitivities_to_json(sens)[0]) == {"name", "params", "output_error"}


_CALIB_TEXT = "once upon a time the fox ran fast through the forest and found magic " * 40


def test_mixed_precision_archive_has_the_uniform_size_and_keeps_its_widths(tmp_path: Path, tiny_hf_llama_factory) -> None:
    src_dir = tiny_hf_llama_factory(tmp_path / "src", tied=True)
    base = dict(codec="hybrid", trajectory_mode="spline", trajectory_ratio=1.0,
                hybrid_sub_codec="spline_quantile", page_size=256)
    config = CodecConfig(**base, bits=4, calibration_samples=2, calibration_length=32)

    profiles, how = measure_sensitivities(
        src_dir, config, bit_widths=WIDTHS, calibration_texts=[_CALIB_TEXT], hessian_cache=tmp_path / "h",
    )
    assert len(profiles) == 28 and set(profiles[0].bit_widths) == set(WIDTHS)
    assert how["calibration_tokens"] == 2 * 32 and how["bit_widths"] == list(WIDTHS)
    assert "output error" in how["proxy"]
    for s in profiles:
        assert all(s.output_error[b] > 0.0 for b in WIDTHS), s.name
        assert s.output_error[3] > s.output_error[6], s.name
    # the cache is kept, so a second measurement does not run the model again
    again, _ = measure_sensitivities(
        src_dir, config, bit_widths=WIDTHS, calibration_texts=[_CALIB_TEXT], hessian_cache=tmp_path / "h",
    )
    assert again == profiles

    plan = plan_bit_widths(profiles, budget_bytes=budget_for_average(profiles, 4.25))
    assert set(plan.values()) <= set(WIDTHS)
    uniform = encode_safetensors_model(
        src_dir, tmp_path / "uniform.waeq", CodecConfig(**base, bits=4), compute_metrics=False,
    ).manifest
    mixed = encode_safetensors_model(
        src_dir, tmp_path / "mixed.waeq", CodecConfig(**base, bits=4), compute_metrics=False, bit_plan=plan,
    ).manifest
    assert mixed.summary_metrics["bit_allocation"]["bits"] == dict(sorted(plan.items()))
    assert abs(mixed.payload_bytes - uniform.payload_bytes) <= 0.01 * uniform.payload_bytes

    with WaeqReader(tmp_path / "mixed.waeq") as reader:
        checked = 0
        for entry in reader.manifest.entries:
            if entry.kind != "trajectory":
                continue
            metas = reader.read_blob(entry).meta["sub_metas"]
            for name, meta in zip(entry.member_names, metas):
                assert meta["bits"] == plan[name], name
                checked += 1
        assert checked == len(plan)

    with EquationCausalLM.from_waeq(tmp_path / "mixed.waeq", device="cpu", residency="compact", verify_checksum=True) as lm:
        assert lm.generate("once upon a time", max_new_tokens=4, do_sample=False).generated_tokens > 0


def test_bit_plan_validation_and_compensation_together(tmp_path: Path, tiny_hf_llama_factory) -> None:
    src_dir = tiny_hf_llama_factory(tmp_path / "src", tied=True)
    base = dict(codec="hybrid", trajectory_mode="spline", trajectory_ratio=1.0,
                hybrid_sub_codec="spline_quantile", page_size=256, bits=4)
    good = {"model.layers.1.mlp.down_proj.weight": 6}
    with pytest.raises(ValueError, match="not being encoded"):
        encode_safetensors_model(src_dir, tmp_path / "x.waeq", CodecConfig(**base), compute_metrics=False,
                                 bit_plan={"no.such.tensor": 6})
    with pytest.raises(ValueError, match="1..8"):
        encode_safetensors_model(src_dir, tmp_path / "x.waeq", CodecConfig(**base), compute_metrics=False,
                                 bit_plan={"model.layers.1.mlp.down_proj.weight": 9})
    compensated = encode_safetensors_model(
        src_dir, tmp_path / "c.waeq", CodecConfig(**base, compensate="gptq", calibration_samples=2, calibration_length=32),
        compute_metrics=False, calibration_texts=[_CALIB_TEXT], bit_plan=good, hessian_cache=tmp_path / "h",
    ).manifest
    assert compensated.summary_metrics["compensation"]["compensated_tensors"] == 28
    assert compensated.summary_metrics["bit_allocation"]["bits"] == good
    with WaeqReader(tmp_path / "c.waeq") as reader:
        entry = next(e for e in reader.manifest.entries if e.kind == "trajectory" and "down_proj" in e.name)
        assert reader.read_blob(entry).meta["sub_metas"][1]["bits"] == 6


def test_cli_plan_bits_then_encode_with_it(tmp_path: Path, capsys, tiny_hf_llama_factory) -> None:
    src_dir = tiny_hf_llama_factory(tmp_path / "src", tied=True)
    text_file = tmp_path / "calib.txt"
    text_file.write_text(_CALIB_TEXT, encoding="utf-8")
    common = ["--codec", "hybrid", "--hybrid-sub-codec", "spline_quantile", "--bits", "4", "--page-size", "256",
              "--calib-text-file", str(text_file), "--calib-samples", "2", "--calib-length", "32",
              "--hessian-cache", str(tmp_path / "h"), "--device", "cpu", "--quiet"]
    plan_file = tmp_path / "plan.json"
    assert cli_main(["plan-bits", str(src_dir), str(plan_file), "--widths", "3,4,5,6", "--budget-bits", "4.25", "--json", *common]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["description"]["tensors"] == 28 and set(summary["bits"].values()) <= {3, 4, 5, 6}
    assert summary["description"]["expected_output_error"] < summary["uniform_expected_output_error"]["4"]
    assert summary["description"]["equivalent_uniform_width"] > 4.0
    plan, document = load_bit_plan(plan_file)
    assert plan == summary["bits"] and len(document["sensitivities"]) == 28
    assert set(document["sensitivities"][0]["output_error"]) == {"3", "4", "5", "6"}

    # the human-readable summary names the proxy, and says it is one
    assert cli_main(["plan-bits", str(src_dir), str(tmp_path / "plan2.json"), "--widths", "3,4,5,6", "--budget-bits", "4.25", *common]) == 0
    text = capsys.readouterr().out
    assert "summed output error of nearest rounding, relative to uniform 4 bits" in text
    assert "equivalent uniform width" in text and "not allocations" in text

    archive = tmp_path / "mixed.waeq"
    assert cli_main(["encode", str(src_dir), str(archive), "--bit-plan", str(plan_file), *common]) == 0
    capsys.readouterr()
    assert cli_main(["inspect", str(archive), "--json"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["summary_metrics"]["bit_allocation"]["bits"] == plan
    assert info["bits_per_param"] < 5.0


def test_cli_edge_plan_needs_no_profile_and_encodes(tmp_path: Path, capsys, tiny_hf_llama_factory) -> None:
    src_dir = tiny_hf_llama_factory(tmp_path / "src", tied=True)
    plan_file = tmp_path / "edge.json"
    common = ["--codec", "hybrid", "--hybrid-sub-codec", "spline_quantile", "--bits", "4", "--page-size", "256",
              "--device", "cpu", "--quiet"]
    # no calibration text and no Hessian cache: the heuristic reads the checkpoint's shapes only
    assert cli_main(["plan-bits", str(src_dir), str(plan_file), "--first-layers", "1", "--last-layers", "1",
                     "--fine-bits", "6", "--json", *common]) == 0
    document = json.loads(capsys.readouterr().out)
    plan, loaded = load_bit_plan(plan_file)
    assert loaded["planner"] == {"kind": "first and last decoder layers at the fine width", "base_bits": 4,
                                 "fine_bits": 6, "first": 1, "last": 1}
    assert len(plan) == 28 and "sensitivities" not in document
    assert {b for n, b in plan.items() if n.startswith(("model.layers.0.", "model.layers.3."))} == {6}
    assert {b for n, b in plan.items() if n.startswith(("model.layers.1.", "model.layers.2."))} == {4}
    assert document["description"]["average_bits"] == pytest.approx(5.0)  # 14 matrices at 4, 14 at 6

    archive = tmp_path / "edge.waeq"
    assert cli_main(["encode", str(src_dir), str(archive), "--bit-plan", str(plan_file), *common]) == 0
    with WaeqReader(archive) as reader:
        entry = next(e for e in reader.manifest.entries if e.kind == "trajectory" and "gate_proj" in e.name)
        by_layer = {name.split(".")[2]: meta["bits"]
                    for name, meta in zip(entry.member_names, reader.read_blob(entry).meta["sub_metas"])}
    assert by_layer == {"0": 6, "1": 4, "2": 4, "3": 6}

    # the fine width has to be a width above the base
    with pytest.raises(SystemExit, match="must be above"):
        cli_main(["plan-bits", str(src_dir), str(tmp_path / "x.json"), "--first-layers", "1", "--fine-bits", "4", *common])


def test_the_budget_counts_the_curve_at_the_records_width() -> None:
    from waeq.types import CodecConfig

    assert curve_bits_for(CodecConfig()) == 0.25  # float16 knots, 128 bits a page of 512
    assert curve_bits_for(CodecConfig(curve_record=67)) == 67 / 512.0
    assert curve_bits_for(CodecConfig(curve_record=35)) == 35 / 512.0

    # the planner's arithmetic takes the record's rate where the budget and the exchanges use it
    sens = _sensitivities(3, count=3)
    for curve in (0.25, 67 / 512.0):
        lo = sum(bytes_for(s.params, WIDTHS[0], curve) for s in sens)
        hi = sum(bytes_for(s.params, WIDTHS[-1], curve) for s in sens)
        budget = lo + 0.5 * (hi - lo)
        plan = plan_bit_widths(sens, budget_bytes=budget, curve_bits=curve)
        spent = sum(bytes_for(s.params, plan[s.name], curve) for s in sens)
        assert spent <= budget + 1e-6
    # the same nominal budget holds more coordinate bits at the record's rate, so its plan
    # reaches at least as far towards the widest width everywhere
    plain_plan = plan_bit_widths(sens, budget_bytes=budget, curve_bits=0.25)
    record_plan = plan_bit_widths(sens, budget_bytes=budget, curve_bits=67 / 512.0)
    at_widest = lambda plan: sum(1 for s in sens if plan[s.name] == WIDTHS[-1])
    assert at_widest(record_plan) >= at_widest(plain_plan)
